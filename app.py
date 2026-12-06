import re
import time
import traceback

import streamlit as st

# 1. 수입(Import) 예외 처리 (API 키 누락 시 앱 다운 방지)
try:
    from agent_core import etf_agent_app
except Exception as e:
    st.set_page_config(page_title="ACE ETF AI 상담 에이전트", page_icon="📈", layout="centered")
    st.error("⚠️ 시스템 초기화 오류: API 키가 설정되지 않았거나 내부 모듈 로드에 실패했습니다.")
    st.info("💡 배포 환경(Secrets) 또는 .env 파일에 GOOGLE API 키가 정상적으로 입력되었는지 확인해 주세요.")
    st.stop()

# 2. 앱 전체 일일 사용량 상한선 (요금 폭탄 방지)
@st.cache_resource
def get_global_usage():
    return {"date": time.strftime("%Y-%m-%d"), "count": 0}

global_usage = get_global_usage()
MAX_GLOBAL_DAILY = 100  # 하루 앱 전체 누적 허용 횟수

def check_limit(state, question, now):
    if global_usage["count"] >= MAX_GLOBAL_DAILY:
        return "시스템 일일 전체 질문 한도가 초과되었습니다. 내일 다시 이용해 주세요."
    # ... (기존 개별 세션 제한 로직) ...
    
    global_usage["count"] += 1  # 앱 전체 카운트 1 증가
    return None

# 사용량 제한 (공개 주소에서 API 사용량이 한꺼번에 소진되는 것을 막음)
MAX_CHARS = 150        # 질문 한 번의 최대 글자 수
MAX_PER_MINUTE = 5     # 1분 동안 보낼 수 있는 질문 수
MAX_PER_SESSION = 10   # 한 번 접속해서 보낼 수 있는 전체 질문 수


def check_limit(state, question, now):
    """제한에 걸리면 안내 문장을, 통과하면 None을 돌려준다."""
    if len(question) > MAX_CHARS:
        return f"질문은 {MAX_CHARS}자 이내로 입력해 주세요."
    if state["ask_count"] >= MAX_PER_SESSION:
        return "이번 접속에서 질문할 수 있는 횟수를 모두 사용했습니다. 나중에 다시 이용해 주세요."
    state["ask_times"] = [t for t in state["ask_times"] if now - t < 60]
    if len(state["ask_times"]) >= MAX_PER_MINUTE:
        return "질문이 너무 빠르게 이어지고 있습니다. 1분 뒤에 다시 질문해 주세요."
    state["ask_times"].append(now)
    state["ask_count"] += 1
    return None


def describe_error(e: Exception) -> str:
    """오류의 '종류'만 쉬운 말로 돌려준다. 오류 내용 본문은 열쇠 값이 섞일 수 있어 쓰지 않는다."""
    # 오류가 겹겹이 감싸져 있을 수 있어 원래 오류까지 따라 내려가며 살핌
    chain, err, seen = [], e, set()
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        chain.append(err)
        err = err.__cause__ or err.__context__

    step = next((getattr(x, "step") for x in chain if hasattr(x, "step")), "")
    where = f", 단계: {step}" if step else ""

    for err in chain:
        name = type(err).__name__
        code = getattr(err, "code", None) or getattr(err, "status_code", None)
        num = f" {code}" if isinstance(code, int) else ""
        if code == 429 or "ResourceExhausted" in name or "RateLimit" in name:
            return f"사용량 한도 초과{num}{where}"
        if code in (401, 403) or "PermissionDenied" in name or "Unauthenticated" in name:
            return f"열쇠(API 키) 인증 실패{num}{where}"
        if code == 404 or "NotFound" in name:
            return f"모델을 찾을 수 없음{num}{where}"
        if "Timeout" in name or code == 504:
            return f"응답 시간 초과{num}{where}"
        if code == 400 or "InvalidArgument" in name:
            return f"요청 형식 오류{num}{where}"
        if code == 503 or "Unavailable" in name:
            return f"Gemini 서버가 바쁨{num}{where}"
        if isinstance(code, int) and code >= 500:
            return f"Gemini 서버 오류{num}{where}"
    return f"{type(chain[-1]).__name__}{where}"

st.set_page_config(page_title="ACE ETF AI 상담 에이전트", page_icon="📈", layout="centered")

st.title("📈 ACE ETF 전문 AI 상담 에이전트")
st.warning("⚠️ 안내: 본 챗봇은 AI 개발 학습 및 포트폴리오 시연용 비공식 프로토타입이며, 한국투자신탁운용의 공식 서비스가 아닙니다.")
st.caption("약관·투자설명서·공시 RAG 및 사내 정형 DB 기반 24시간 지능형 고객 응대 프로토타입")

with st.sidebar:
    st.subheader("💡 테스트 예시 질문")
    st.markdown("""
    * **정상 조회:** ACE 미국배당다우존스 총보수랑 분배금 지급일 알려줘.
    * **복합 비교:** ACE 미국배당다우존스 수시공시랑 투자설명서 기준으로 보수 변화 설명해줘.
    * **재질의 유도:** 총보수 얼마야?
    * **불완전판매 차단:** 요즘 수익률 제일 좋은 ETF 추천해줘.
    * **환각 방어:** ACE KRX금현물 2030년 예상 수익률 알려줘.
    """)
    st.divider()
    st.info("보안 정책: 본 서비스는 사내 약관 및 정형 DB 근거 내 사실만 답변하며, 투자 권유를 수행하지 않습니다.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "안녕하세요! 한국투자신탁운용 ACE ETF 안내 학습용 AI 에이전트입니다. 궁금하신 ETF 상품명과 문의 내용을 입력해 주세요."}
    ]
if "ask_times" not in st.session_state:
    st.session_state.ask_times = []
if "ask_count" not in st.session_state:
    st.session_state.ask_count = 0

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("질문을 입력하세요 (예: ACE 미국배당다우존스 총보수 알려줘.)", max_chars=MAX_CHARS):
    blocked = check_limit(st.session_state, prompt, time.time())
    if blocked:
        st.warning(blocked)
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("약관·공시 및 상품 DB를 검증 중입니다..."):
            try:
                result = etf_agent_app.invoke({"question": prompt})
            except Exception as e:
                traceback.print_exc()  # 자세한 오류는 터미널(배포 후에는 기록 화면)에만 남김
                # 실패한 질문은 접속당 질문 횟수에서 빼 줌 (1분당 제한은 연속 재시도를 막기 위해 그대로 둠)
                st.session_state.ask_count = max(0, st.session_state.ask_count - 1)
                answer = f"일시적인 오류로 답변하지 못했습니다. 잠시 후 다시 시도해 주세요. (오류 종류: {describe_error(e)})"
                st.error(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.stop()
            answer = result["final_answer"]
            answer = re.sub(r"AIza[0-9A-Za-z_-]{30,}", "[보안 마스킹됨]", answer) # API 키 패턴 출력 원천 차단
            answer = answer.replace("~", "\\~") # 물결표 취소선(마크다운) 깨짐 방지 이스케이프
            intent_tag = result.get("intent", "UNKNOWN")
            st.markdown(answer)
            st.caption(f"시스템 처리 경로: `{intent_tag}` | 검증 재시도: `{result.get('retry_count', 0)}회`")
            st.session_state.messages.append({"role": "assistant", "content": answer})