"""AI 뉴스레터 에이전트: 수집 → 선별 → 작성 → 검수 → 발행.

필요한 환경 변수
  OPENAI_API_KEY       (필수) 선별, 작성, 검수에 쓰는 OpenAI API 키
  DISCORD_WEBHOOK_URL  (선택) 없으면 보내지 않고 내용만 출력한다
  DRY_RUN              "0"일 때만 실제로 보낸다. 설정하지 않으면 보내지 않는다
"""
import json
import operator
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from typing import Annotated, TypedDict

import feedparser
import requests
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from openai import OpenAI
from pydantic import BaseModel, Field

# ── 설정 ──────────────────────────────────────────────────────────────

# 누가 요청하는지 알리는 이름표. 없으면 요청을 거절하는 사이트가 있다
UA = {"User-Agent": "Mozilla/5.0 (newsletter-agent-course)"}
KST = timezone(timedelta(hours=9))       # 한국 시간

MODEL = "gpt-4.1-mini"                   # 선별, 요약, 검수에 함께 쓰는 모델
client = None                            # main()에서 OPENAI_API_KEY를 확인한 뒤 만든다

MIN_SUMMARY = 60                         # 브리핑을 쓰려면 요약이 이 정도는 있어야 한다

SOURCES = [
    ("OpenAI",     "https://openai.com/blog/rss.xml"),
    ("Google AI",  "https://blog.google/technology/ai/rss/"),
    ("TechCrunch", "https://techcrunch.com/category/artificial-intelligence/feed/"),
    ("The Verge",  "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml"),
    ("AI타임스",    "https://www.aitimes.com/rss/allArticle.xml"),
]

EXCLUDE_WORDS = ["할인", "이벤트", "웨비나"]   # 제목에 이 단어가 들어 있으면 뺀다

BATCH = 40          # 예선에서 한 번에 비교할 기사 수
FINAL_POOL = 10     # 본선에서 먼저 고를 건수. 같은 사건과 소스 초과분을 뺀 뒤 TARGET건만 남긴다
TARGET = 5          # 최종으로 고를 기사 수
SURVIVE_PER_SOURCE = 4   # 예선은 소스별로 치르고, 소스마다 이만큼만 본선에 올린다
FINAL_PER_SOURCE = 2     # 최종 기사 중 한 소스에서 나올 수 있는 최대 건수

# 무엇을 중요하게 볼지 정하는 기준. 예선과 본선이 같은 기준을 쓴다
CRITERIA = ("독자는 AI를 실제 제품에 붙이는 국내 개발팀입니다.\n"
            "- 이번 주 일하는 방식이 바뀔 만한가\n"
            "- 지금 쓰는 도구와 API의 가격, 한도, 정책이 실제로 변했나\n"
            "버릴 것: 발표 예정이나 로드맵만 있는 소식, 업무 협약, 투자 유치, 수상 같은 홍보성 소식")

# 누구를 위해 어떤 말투로 쓸지, 무엇을 근거로 쓸지 정한다
WRITER = ("당신은 국내 개발팀을 위한 AI 뉴스레터 기자입니다.\n"
          "아래 기사의 제목과 요약만 읽고 헤드라인, 요약, 왜 중요한지를 쓰세요.\n"
          "요약에 없는 숫자, 이름, 날짜, 사실은 쓰지 마세요.\n"
          "'주목된다', '기대를 모은다' 같은 기자체 표현은 쓰지 마세요.\n"
          "headline은 20자 내외로 핵심만 쓰고, 30자를 넘기지 마세요.\n"
          "why에는 요약에 나온 구체적인 숫자, 기능, 정책, 제품 이름 중 하나 이상을 넣고, "
          "독자가 확인하거나 바꿀 일을 쓰세요. "
          "'국내 개발팀에게는'으로 시작하거나 '중요한 영향', '중요한 참고'처럼 "
          "어느 기사에나 붙는 문장은 쓰지 마세요.")

MIN_HANGUL = 0.3    # 글자 중 한글이 이 비율보다 적으면 한국어가 아니라고 본다
HEADLINE_MAX = 30   # 헤드라인이 이 글자 수를 넘으면 짧게 다시 쓰게 한다

# 어느 기사에나 붙는 why의 흔한 표현. 이 표현이 들어 있거나 '국내 개발팀'으로 시작하면 일반론으로 본다
GENERIC_WHY = ["중요한 영향", "중요한 참고", "중요한 기술적", "중요한 신호", "중요한 변화",
               "기회를 제공", "참고가 된다", "참고 자료", "가능성이 높아졌다"]

# 문제 종류 → (로그에 쓸 이름, 다시 쓸 때 덧붙일 말)
REWRITE_NOTES = {
    "ko":       ("한국어", "headline, summary, why를 모두 반드시 한국어로 쓰세요."),
    "headline": ("헤드라인 길이", f"headline이 너무 깁니다. {HEADLINE_MAX}자 이내로 핵심만 짧게 쓰세요."),
    "why":      ("why 일반론", "why가 어느 기사에나 붙는 일반론입니다. 요약에 나온 구체적인 숫자, 기능, 정책, "
                              "제품 이름을 하나 이상 넣고 독자가 확인하거나 바꿀 일을 쓰세요. "
                              "'국내 개발팀에게는'으로 시작하지 말고 '중요한 영향', '중요한 참고' 같은 표현도 쓰지 마세요."),
}

CHECKER = ("뉴스 브리핑이 받은 요약에서 뒷받침되는지 판정하세요.\n"
           "- 헤드라인과 요약: 받은 요약에 있는 내용만 담아야 합니다.\n"
           "- why: 받은 요약에서 이끌어 낸 해석과 권고는 괜찮습니다. "
           "받은 요약에 없는 숫자, 이름, 날짜, 출시 여부 같은 사실을 새로 주장하면 문제입니다.\n"
           "번역이나 단위 환산은 문제가 아닙니다.")

# Discord가 정한 한도. 넘으면 전송이 실패한다
TITLE_MAX, DESC_MAX, EMBED_MAX = 256, 4096, 10
TOTAL_MAX = 5800                         # 실제 한도는 6000자이고, 조금 여유를 둔다

# 소스 이름 → 카드 왼쪽 띠 색. Discord는 색을 정수로 받는다 (0xRRGGBB)
SOURCE_COLORS = {
    "OpenAI":     0x10A37F,
    "Google AI":  0x4285F4,
    "TechCrunch": 0x0A9E01,
    "The Verge":  0x7B2FF7,
    "AI타임스":    0xE53935,
    "HF Papers":  0xFFB400,
}
DEFAULT_COLOR = 0x99AAB5                 # 목록에 없는 소스는 회색
HEADER_COLOR = 0x2B2D31                  # 머리말 카드는 어두운 회색


# ── State ─────────────────────────────────────────────────────────────

# Annotated[list, operator.add]가 붙은 칸은 새 값이 오면 덮어쓰지 않고 뒤에 이어 붙인다
class Brief(TypedDict):
    hours:     int                              # 최근 몇 시간의 기사를 모을지
    collected: list                             # ① 수집한 기사
    picked:    list                             # ② 선별한 기사
    drafted:   Annotated[list, operator.add]    # ③ 요약한 초안
    verified:  list                             # ④ 검수를 통과한 기사
    log:       Annotated[list, operator.add]    # 노드마다 남기는 기록


INIT = {"hours": 24, "collected": [], "picked": [], "drafted": [], "verified": [], "log": []}


# ── ① 수집 ────────────────────────────────────────────────────────────

def strip_tags(s):
    """<p> 같은 HTML 태그를 지우고 글자만 남긴다."""
    return re.sub(r"<[^>]+>", "", s or "").strip()


def published_at(entry):
    """글이 올라온 시각을 돌려준다. 날짜가 없으면 None."""
    t = entry.get("published_parsed")
    if not t:
        return None
    # 시간대를 적지 않은 소스(AI타임스)는 한국 시간으로 읽는다
    has_zone = re.search(r"(Z|[A-Z]{3}|[+-]\d{2}:?\d{2})$", entry.get("published", "").strip())
    return datetime(*t[:6], tzinfo=timezone.utc if has_zone else KST)


def load_feed(url):
    """피드를 내려받아 글 목록을 돌려준다."""
    r = requests.get(url, headers=UA, timeout=20)
    r.raise_for_status()
    return feedparser.parse(r.content).entries


def intro_text(entry):
    """RSS 글 한 건에서 기사 소개 글을 꺼낸다. content 칸이 있으면 그 칸, 없으면 summary 칸."""
    content = strip_tags(entry["content"][0]["value"]) if entry.get("content") else ""
    return content or strip_tags(entry.get("summary", ""))


def link_key(url):
    """같은 글인지 비교할 때 쓸 주소를 만든다. utm_ 꼬리표만 뗀다."""
    return re.sub(r"utm_\w+=[^&]*&?", "", url).rstrip("?&/")


def drop_duplicates(items):
    """주소가 같은 글은 처음 나온 하나만 남긴다."""
    first = {}
    for it in items:
        first.setdefault(link_key(it["url"]), it)
    return list(first.values())


def from_rss(hours):
    """RSS에서 최근 글을 모아 (기사 목록, 응답이 없던 소스의 이름)을 돌려준다."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    items, dead = [], []
    for name, url in SOURCES:
        try:
            entries = load_feed(url)
        except Exception:
            dead.append(name)           # 한 곳이 실패해도 멈추지 않고, 이름을 적어 둔다
            continue
        for e in entries:
            at = published_at(e)
            if not at or at < cutoff:   # 날짜가 없거나 오래된 글은 건너뛴다
                continue
            items.append({"title": e.title, "url": e.link, "source": name, "at": at,
                          "summary": intro_text(e)[:1000]})
    return items, dead


def from_hf_papers(hours, min_upvotes=10):
    """Hugging Face Daily Papers에서 추천을 많이 받은 논문을 가져온다."""
    r = requests.get("https://huggingface.co/api/daily_papers", headers=UA, timeout=20,
                     params={"limit": 50})
    r.raise_for_status()

    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    items = []
    for x in r.json():
        p = x["paper"]
        at = datetime.fromisoformat(p["submittedOnDailyAt"].replace("Z", "+00:00"))
        if at < cutoff or p.get("upvotes", 0) < min_upvotes:
            continue
        items.append({"title": p["title"], "url": f"https://huggingface.co/papers/{p['id']}",
                      "source": "HF Papers", "at": at, "summary": p.get("summary", "")[:1000]})
    return items


# 이름과 함수를 짝지어 둔다. 다른 API를 더할 때는 여기에 한 줄을 추가한다
API_SOURCES = [("HF Papers", from_hf_papers)]


def drop_promo(items):
    """제목에 제외 단어가 든 글을 빼고 (남은 글, 뺀 글 목록)을 돌려준다."""
    kept, dropped = [], []
    for it in items:
        if any(w in it["title"] for w in EXCLUDE_WORDS):
            dropped.append(it)
        else:
            kept.append(it)
    return kept, dropped


def collect_log(hours, items, dead):
    """수집 결과를 로그 한 줄로 만든다."""
    line = f"① 수집   최근 {hours}시간 · {len(items)}건"
    return line + (f" · 응답 없음 {dead}" if dead else "")


def collect(s: dict) -> dict:
    items, dead = from_rss(s["hours"])                 # 1) RSS에서 모은다
    for name, fetch in API_SOURCES:                    # 2) API에서 모아 뒤에 붙인다
        try:
            items += fetch(s["hours"])
        except Exception:
            dead.append(name)
    items = drop_duplicates(items)                     # 3) 모두 합친 다음 중복을 거른다
    items, dropped = drop_promo(items)                 # 4) 제목에 제외 단어가 든 글을 뺀다

    line = collect_log(s["hours"], items, dead) + f" · 제외 {len(dropped)}건"
    log = [line] + [f"   제외 [{d['source']}] {d['title']}" for d in dropped]
    return {"collected": items, "log": log}


# ── ② 선별 ────────────────────────────────────────────────────────────

class Pick(BaseModel):
    index: int = Field(description="후보 목록에서의 번호")
    reason: str = Field(description="왜 골랐는지 한 문장")
    event: str = Field(description="이 기사가 다루는 사건을 짧은 이름으로. 같은 사건이면 같은 이름")


class Shortlist(BaseModel):
    picks: list[Pick]


def ask_picks(items, n):
    """예선용: 기사 목록을 한 번에 보여 주고 중요한 순서대로 n건을 고르게 한다."""
    listing = "\n".join(f"{i}. [{it['source']}] {it['title']}" for i, it in enumerate(items))
    out = client.chat.completions.parse(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content":
                   f"{CRITERIA}\n\n아래 목록을 서로 비교해 중요한 순서대로 {n}건을 고르세요. "
                   "같은 사건을 다룬 기사는 하나만 고르세요."},
                  {"role": "user", "content": listing}],
        response_format=Shortlist).choices[0].message.parsed
    # 목록에 없는 번호를 답할 수 있으므로 확인하고, 부탁한 건수까지만 쓴다
    return [items[p.index] for p in out.picks if 0 <= p.index < len(items)][:n]


def ask_ranked(items, n):
    """본선용: 중요한 순서대로 n건을 고르고, 기사마다 사건 이름(event)도 함께 돌려준다."""
    listing = "\n".join(f"{i}. [{it['source']}] {it['title']}" for i, it in enumerate(items))
    out = client.chat.completions.parse(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content":
                   f"{CRITERIA}\n\n아래 목록을 서로 비교해 중요한 순서대로 {n}건을 고르세요. "
                   "각 기사의 event에는 그 기사가 다루는 사건을 짧은 이름으로 적고, "
                   "같은 사건이면 반드시 같은 이름을 쓰세요."},
                  {"role": "user", "content": listing}],
        response_format=Shortlist).choices[0].message.parsed
    # (기사, 사건 이름, 고른 이유) 세 값을 중요한 순서대로 돌려준다
    return [(items[p.index], p.event, p.reason) for p in out.picks if 0 <= p.index < len(items)][:n]


class SameEvent(BaseModel):
    groups: list[list[int]] = Field(
        description="같은 소식을 다루는 기사 번호끼리 묶은 목록. 겹치는 기사가 없으면 빈 목록")


def find_duplicates(items):
    """후보 목록에서 같은 소식을 다루는 기사를 찾는다. 묶음마다 앞 번호(= 더 중요하게 고른 기사)만
    남기고, 나머지 기사의 번호를 집합으로 돌려준다."""
    if len(items) < 2:
        return set()
    listing = "\n".join(f"{i}. [{it['source']}] {it['title']} | {it['summary'][:100]}"
                        for i, it in enumerate(items))
    out = client.chat.completions.parse(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content":
                   "아래 기사 중 같은 소식을 다루는 기사끼리 묶으세요. 같은 회사의 같은 발표나 같은 날의 같은 "
                   "업데이트, 같은 정책 변경, 같은 사건은 매체와 언어가 달라도 같은 소식입니다. "
                   "주제만 비슷하고 소식이 다르면 묶지 마세요. 겹치는 기사가 없으면 groups를 빈 목록으로 답하세요."},
                  {"role": "user", "content": listing}],
        response_format=SameEvent).choices[0].message.parsed
    dup = set()
    for g in out.groups:
        ids = sorted({i for i in g if 0 <= i < len(items)})   # 목록에 없는 번호는 무시한다
        dup.update(ids[1:])                                   # 묶음에서 가장 앞선 기사만 남긴다
    return dup


def drop_same_event(ranked, target, max_per_source=None):
    """event가 같은 기사와 한 소스에서 너무 많은 기사를 빼고 target건까지 고른다.
    (남은 기사, 같은 사건이라 뺀 기사, 소스 제한으로 뺀 기사)를 돌려준다."""
    kept, same_event, over_cap, seen, count = [], [], [], set(), {}
    for it, event, _reason in ranked:
        key = event.strip().lower()
        if key in seen:
            same_event.append(it)
            continue
        if max_per_source is not None and count.get(it["source"], 0) >= max_per_source:
            over_cap.append(it)
            continue
        seen.add(key)
        count[it["source"]] = count.get(it["source"], 0) + 1
        kept.append(it)
        if len(kept) == target:
            break
    return kept, same_event, over_cap


def source_counts(items):
    """소스별 건수를 '소스 건수' 형태의 글로 만든다. 많은 순서로 나열한다."""
    counts = {}
    for it in items:
        counts[it["source"]] = counts.get(it["source"], 0) + 1
    return " · ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1])) or "없음"


def select(s: dict) -> dict:
    items = s["collected"]
    if not items:                                  # 모은 기사가 없으면 LLM을 부르지 않는다
        return {"picked": [], "log": ["② 선별   0건"]}

    # 예선: 소스별로 따로 치러서 한 소스가 본선을 차지하지 못하게 한다
    # 한 소스의 기사가 40건을 넘으면 40건씩 잘라 묶음마다 비교한다
    by_source = {}
    for it in items:
        by_source.setdefault(it["source"], []).append(it)
    survivors = []
    for group in by_source.values():
        for i in range(0, len(group), BATCH):
            chunk = group[i:i + BATCH]
            # 소스당 통과 건수보다 적으면 비교할 필요 없이 모두 올린다 (LLM을 부르지 않는다)
            survivors += chunk if len(chunk) <= SURVIVE_PER_SOURCE else ask_picks(chunk, SURVIVE_PER_SOURCE)

    # 본선: 후보를 넉넉히 고르게 하고, 코드로 같은 사건과 소스 초과분을 걸러 5건을 만든다
    ranked = ask_ranked(survivors, FINAL_POOL)
    # 본선에서 모델이 적은 '고른 이유'. 로그에 남기려고 기사 주소를 열쇠로 모아 둔다
    reasons = {it["url"]: reason for it, _event, reason in ranked}

    # 같은 소식을 다룬 기사는 모델에게 한 번 더 묻는다. 사건 이름이 달라도 잡기 위해서다
    check_note = []
    try:
        dup_idx = find_duplicates([it for it, _event, _reason in ranked])
    except Exception as ex:                    # 검사가 실패해도 선별은 계속하되, 실패했다고 로그에 남긴다
        dup_idx = set()
        check_note = [f"   같은 소식 검사 실패 · {type(ex).__name__}"]
    same_story = [ranked[i][0] for i in sorted(dup_idx)]
    ranked = [r for i, r in enumerate(ranked) if i not in dup_idx]

    finals, same_event, over_cap = drop_same_event(ranked, TARGET, max_per_source=FINAL_PER_SOURCE)

    log = [f"② 선별   {len(items)} → 예선 {len(survivors)} → 본선 후보 {FINAL_POOL} → {len(finals)}건"
           f" · 중복 제외 {len(same_story) + len(same_event)}건 · 소스 제한 제외 {len(over_cap)}건",
           f"   소스별  수집 [{source_counts(items)}] → 예선 [{source_counts(survivors)}]"
           f" → 최종 [{source_counts(finals)}]"]
    # 최종으로 뽑힌 기사마다 본선의 선택 이유를 남긴다 (중요한 순서대로)
    log += [f"   선택 {i}. [{d['source']}] {d['title']} — {reasons.get(d['url'], '')}"
            for i, d in enumerate(finals, 1)]
    log += check_note
    log += [f"   중복 제외(같은 소식) [{d['source']}] {d['title']}" for d in same_story]
    log += [f"   중복 제외(같은 사건 이름) [{d['source']}] {d['title']}" for d in same_event]
    log += [f"   소스 제한 제외 [{d['source']}] {d['title']}" for d in over_cap]
    return {"picked": finals, "log": log}


# ── ③ 작성 ────────────────────────────────────────────────────────────

class Draft(BaseModel):
    headline: str = Field(description="20자 내외의 한국어 헤드라인. 30자를 넘기지 않는다")
    summary:  str = Field(description="받은 요약의 내용을 한국어 한두 문장으로. ~합니다체, 과장 없이 건조하게")
    why:      str = Field(description="받은 요약에 나온 구체적인 숫자, 기능, 정책, 제품 이름과 연결해 "
                                      "독자가 확인하거나 바꿀 일을 한국어 한 문장으로. 어느 기사에나 붙는 일반론은 쓰지 않는다")


def draft(title, given, note=""):
    """기사 제목과 받은 요약을 읽고 세 칸짜리 브리핑을 쓴다."""
    return client.chat.completions.parse(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": WRITER},
                  {"role": "user", "content": f"[제목]\n{title}\n\n[요약]\n{given}{note}"}],
        response_format=Draft).choices[0].message.parsed


def hangul_ratio(text):
    """글자(문자) 중 한글의 비율을 돌려준다. 숫자와 기호는 세지 않는다."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("가" <= c <= "힣" for c in letters) / len(letters)


def is_korean(d):
    """headline과 summary가 모두 한글 비율 기준을 넘는지 확인한다."""
    return hangul_ratio(d.headline) >= MIN_HANGUL and hangul_ratio(d.summary) >= MIN_HANGUL


def is_generic_why(why):
    """why가 어느 기사에나 붙는 일반론인지 확인한다. '국내 개발팀'으로 시작하거나 흔한 표현이 들어 있으면 그렇다고 본다."""
    why = why.strip()
    return why.startswith("국내 개발팀") or any(p in why for p in GENERIC_WHY)


def draft_problems(d):
    """브리핑에서 코드로 확인할 수 있는 문제를 찾아 REWRITE_NOTES의 열쇠 목록으로 돌려준다."""
    problems = []
    if not is_korean(d):
        problems.append("ko")
    if len(d.headline) > HEADLINE_MAX:
        problems.append("headline")
    if is_generic_why(d.why):
        problems.append("why")
    return problems


def draft_ko(title, given):
    """브리핑을 쓰고, 문제가 있으면 모아서 딱 한 번만 다시 요청한다.
    (브리핑, 재요청한 문제 목록, 재요청 후에도 남은 문제 목록)을 돌려준다."""
    d = draft(title, given)
    problems = draft_problems(d)
    if not problems:
        return d, [], []
    note = "\n\n[주의] 이전 답에 문제가 있었습니다. 아래를 지켜서 다시 쓰세요.\n" + \
           "\n".join(f"- {REWRITE_NOTES[p][1]}" for p in problems)
    d = draft(title, given, note=note)          # 재요청은 딱 한 번. 반복문이 없다
    return d, problems, draft_problems(d)


# report 하나가 받는 입력. 전체 State가 아니라 기사 한 건만 받는다
class ReportIn(TypedDict):
    item: dict


def fan_report(s: dict):
    """select가 끝난 뒤 어디로 갈지 정한다."""
    if not s["picked"]:
        return "publish"                 # 고른 기사가 없으면 바로 발행으로 간다
    return [Send("report", {"item": it}) for it in s["picked"]]


def report(s: ReportIn) -> dict:
    """기사 한 건의 받은 요약으로 세 칸짜리 브리핑을 쓴다. 한국어가 아니면 한 번 다시 쓴다."""
    it = s["item"]
    given = it["summary"]
    if len(given) < MIN_SUMMARY:
        return {"drafted": [], "log": [f"③ 작성   {it['source']} · 제외 (요약 {len(given)}자)"]}

    d, retried, still_bad = draft_ko(it["title"], given)
    note = ""
    if retried:
        note = " · 재요청(" + "·".join(REWRITE_NOTES[p][0] for p in retried) + ")"
        if still_bad:
            note += " 후에도 남음(" + "·".join(REWRITE_NOTES[p][0] for p in still_bad) + ")"
    # summary 칸은 새로 쓴 한국어 요약으로 바뀌므로, 검수에 쓸 받은 요약은 given에 따로 남긴다
    return {"drafted": [{**it, "given": given, **d.model_dump()}],
            "log": [f"③ 작성   {it['source']} · 요약 {len(given)}자{note}"]}


# ── ④ 검수 ────────────────────────────────────────────────────────────

class Verdict(BaseModel):
    ok:       bool      = Field(description="브리핑이 받은 요약에 근거하면 true")
    problems: list[str] = Field(description="받은 요약에 근거가 없는 부분. 없으면 빈 목록")


def check(d):
    """브리핑 한 건을 받은 요약과 대조한다. why까지 함께 본다."""
    return client.chat.completions.parse(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": CHECKER},
                  {"role": "user", "content": f"[받은 요약]\n{d['given']}\n\n[헤드라인]\n{d['headline']}\n\n"
                                              f"[요약]\n{d['summary']}\n\n[why]\n{d['why']}"}],
        response_format=Verdict).choices[0].message.parsed


def rewrite(d, problems):
    """검수에서 지적된 문제를 알려 주고 브리핑을 한 번 다시 쓰게 한다."""
    fix = (f"[이전 브리핑]\n헤드라인: {d['headline']}\n요약: {d['summary']}\nwhy: {d['why']}\n\n"
           "[검수에서 지적된 문제]\n" + "\n".join(f"- {p}" for p in problems) + "\n\n"
           "위 문제를 고쳐서 다시 쓰세요. 받은 요약에 근거가 있는 내용만 남기고, "
           "없는 숫자, 이름, 날짜, 사실은 빼세요.")
    return client.chat.completions.parse(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": WRITER},
                  {"role": "user", "content": f"[제목]\n{d['title']}\n\n[요약]\n{d['given']}\n\n{fix}"}],
        response_format=Draft).choices[0].message.parsed


def repeated_openers(items, n=6):
    """why의 첫 n글자가 같은 카드가 둘 이상이면 (첫머리, 건수) 목록으로 돌려준다."""
    counts = {}
    for d in items:
        key = d["why"].strip()[:n]
        counts[key] = counts.get(key, 0) + 1
    return [(k, c) for k, c in counts.items() if c >= 2]


def verify(s: dict) -> dict:
    kept, details, fixed = [], [], 0
    for d in s["drafted"]:
        v = check(d)                                   # 1) 처음 쓴 브리핑을 검사한다
        if v.ok:
            kept.append(d)
            continue

        # 2) 떨어졌으면 문제점을 알려 주고 딱 한 번만 다시 쓴다
        new = {**d, **rewrite(d, v.problems).model_dump()}
        v2 = check(new)                                # 3) 다시 쓴 글도 같은 검수를 거친다
        if v2.ok:
            kept.append(new)
            fixed += 1
            details.append(f"   재작성 통과 {d['source']} · {new['headline']}")
        else:                                          # 4) 또 떨어지면 버린다
            details.append(f"   재작성 후에도 불합격 {d['source']} · {d['headline']} · {v2.problems}")

    # 카드마다 why의 첫머리가 같으면 같은 틀로 찍어 낸 문장이라는 뜻이므로 경고만 남긴다
    for opener, n in repeated_openers(kept):
        details.append(f"   주의 why 시작이 같은 카드 {n}건 · '{opener}'")

    head = f"④ 검수   {len(s['drafted'])} → {len(kept)}건 · 재작성 통과 {fixed}건"
    return {"verified": kept, "log": [head] + details}


# ── ⑤ 발행 ────────────────────────────────────────────────────────────

def embed_size(embeds):
    """카드 전체의 글자 수를 센다."""
    return sum(len(e["title"]) + len(e["description"]) + len(e.get("footer", {}).get("text", ""))
               for e in embeds)


def build_embeds(day, articles):
    """기사 목록을 Discord 카드 목록으로 바꾼다. 소스마다 색이 다르고, 머리말에 헤드라인 목록이 들어간다."""
    if not articles:                 # 기사가 없는 날에도 한 장은 보낸다
        return [{"title": f"🗞️ {day}", "description": "오늘은 새 소식이 없습니다.",
                 "color": HEADER_COLOR}]

    heads = "\n".join(f"{i}. {a['headline']}" for i, a in enumerate(articles, 1))
    embeds = [{"title": f"🗞️ {day} · AI 브리핑",
               "description": f"오늘은 {len(articles)}건을 골랐습니다.\n\n{heads}"[:DESC_MAX],
               "color": HEADER_COLOR}]

    for i, a in enumerate(articles, 1):
        embeds.append({
            "title": f"{i}. {a['headline']}"[:TITLE_MAX],
            "description": f"{a['summary']}\n\n💡 **{a['why']}**"[:DESC_MAX],
            "url": a["url"],         # 제목을 누르면 원문으로 간다
            "color": SOURCE_COLORS.get(a["source"], DEFAULT_COLOR),
            "footer": {"text": f"{a['source']} · {a['when']}"},
        })

    # 한도를 넘으면 뒤에 있는 기사부터 뺀다. 머리말 카드는 남긴다
    while len(embeds) > 1 and (len(embeds) > EMBED_MAX or embed_size(embeds) > TOTAL_MAX):
        embeds.pop()
    return embeds


def send(day, articles, dry_run=True):
    """카드를 만들어 보낸다. dry_run이거나 웹훅 주소가 없으면 보내지 않고 내용만 출력한다."""
    embeds = build_embeds(day, articles)
    webhook = os.environ.get("DISCORD_WEBHOOK_URL")
    if dry_run or not webhook:
        print(f"[dry-run] embed {len(embeds)}개 · 보내지 않음")
        print(json.dumps(embeds, ensure_ascii=False, indent=2))
        return False
    r = requests.post(webhook, json={"username": "편집실", "embeds": embeds}, timeout=20)
    r.raise_for_status()             # 전송에 실패하면 에러를 내서 바로 알 수 있게 한다
    return True


def publish(s: dict) -> dict:
    # 받은 요약(given)처럼 발행에 필요 없는 값은 빼고 넘긴다
    articles = [{"headline": a["headline"], "summary": a["summary"], "why": a["why"],
                 "url": a["url"], "source": a["source"],
                 "when": a["at"].astimezone(KST).strftime("%m-%d %H:%M")}
                for a in s["verified"]]
    today = datetime.now(KST).strftime("%Y-%m-%d")

    # DRY_RUN이 "0"일 때만 실제로 보낸다. 설정하지 않으면 보내지 않는다
    sent = send(today, articles, dry_run=os.environ.get("DRY_RUN", "1") != "0")

    count = f"{len(articles)}건" if articles else "새 소식 없음"
    return {"log": [f"⑤ 발행   {count} · {'보냄' if sent else 'dry-run'}"]}


# ── 그래프 ────────────────────────────────────────────────────────────

def build():
    g = StateGraph(Brief)
    g.add_node("collect", collect)
    g.add_node("select", select)
    g.add_node("report", report)
    g.add_node("verify", verify)
    g.add_node("publish", publish)
    g.add_edge(START, "collect")
    g.add_edge("collect", "select")
    g.add_conditional_edges("select", fan_report, ["report", "publish"])   # 0건이면 publish로 바로 간다
    g.add_edge("report", "verify")       # report가 모두 끝나면 verify가 한 번 실행된다
    g.add_edge("verify", "publish")
    g.add_edge("publish", END)
    return g


def run(**changes):
    """run(hours=48)처럼 부르면 그 값만 바꿔서 실행한다."""
    return build().compile().invoke({**INIT, **changes})


def main():
    global client
    # 윈도우 콘솔에서도 한글과 이모지가 깨지지 않게 한다
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY 환경 변수가 없습니다.")
    client = OpenAI()                    # 환경 변수에 넣은 키를 자동으로 읽는다

    result = run()
    print()
    for line in result["log"]:
        print(line)


if __name__ == "__main__":
    main()
