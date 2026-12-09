import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

st.set_page_config(page_title="소노체크 SonoCheck", page_icon="🎀", layout="wide")


# ── 모델 불러오기 (한 번만 불러와 재사용) ──
@st.cache_resource
def load_models():
    return keras.models.load_model("model.keras")


model = load_models()


# ── 예측 함수 (모델 담당 이효주 · Colab 학습과 같은 전처리) ──
def preprocess(img):
    """PIL 사진 → (1, 96, 96, 3), 0~1"""
    img = img.convert("L").resize((96, 96), Image.BILINEAR)   # 흑백 · 96×96
    x = np.array(img, dtype="float32") / 255.0                 # 0~255 → 0~1
    x = np.repeat(x[..., np.newaxis], 3, axis=-1)              # 1채널 → 3채널
    return x[np.newaxis, ...]


def predict_breast(img):
    """PIL 사진 → {'악성': p, '양성': 1-p}"""
    p = float(model.predict(preprocess(img), verbose=0)[0][0])  # 모델 출력 = 악성 확률
    return {"악성": p, "양성": 1 - p}


# ── 결과 단계와 안전장치 (기획서 기준) ──
def risk_level(p):
    """악성 확률 → (단계, 색 상자, 안내 문구)"""
    if p < 0.4:
        return "낮음", st.success, "악성 가능성이 낮아요."
    if p <= 0.6:
        return "재검사 권장", st.warning, "판단이 애매합니다. 전문의 판독을 꼭 받으세요."
    return "높음", st.error, "악성 가능성이 높아요. 빨리 병원에 방문하세요."


def is_grayscale(img, tol=12):
    """R·G·B 값이 거의 같으면 흑백 사진"""
    a = np.array(img.convert("RGB")).astype(int)
    return (np.abs(a[..., 0] - a[..., 1]).mean() < tol
            and np.abs(a[..., 1] - a[..., 2]).mean() < tol)


# ── 화면 ──
st.title("🎀 소노체크 SonoCheck")
st.caption("⚠️ 수업용 시제품입니다. 이 앱은 진단이 아닌 참고용입니다. "
           "최종 판단은 반드시 의사에게 받으세요.")

with st.sidebar:
    st.header("초음파 사진 올리기")
    up = st.file_uploader("흑백 유방 초음파 사진 (PNG · JPG)", type=["png", "jpg", "jpeg"])
    st.divider()
    st.markdown("**결과 단계 기준**")
    st.markdown("- 🟢 낮음: 악성 확률 40% 미만\n"
                "- 🟡 재검사 권장: 40% 이상 60% 이하\n"
                "- 🔴 높음: 60% 초과")
    st.caption("핑크리본 팀 · 의료인공지능실무 PBL")

tab1, tab2 = st.tabs(["초음파 판독", "앱 소개"])

with tab1:
    if up is None:
        st.info("왼쪽에서 유방 초음파 사진을 올리세요.")
    else:
        img = Image.open(up)
        c1, c2 = st.columns(2)
        c1.image(img, caption="올린 사진", width="stretch")
        with c2:
            # 안전장치 ③ 엉뚱한 입력 막기
            if not is_grayscale(img):
                st.error("흑백 초음파 사진만 올려 주세요.")
            else:
                p = predict_breast(img)["악성"]
                level, box, msg = risk_level(p)
                st.metric("악성 확률", f"{p * 100:.1f}%")
                st.progress(p)
                # 안전장치 ① 재검사 권장 포함
                box(f"위험 단계: **{level}** · {msg}")
                # 안전장치 ② 행동 안내
                st.caption("정확한 진단은 유방외과 · 영상의학과 전문의에게 받으세요.")

with tab2:
    st.subheader("소노체크는 어떤 앱인가요?")
    st.write("유방 초음파 사진을 올리면 AI가 악성일 가능성을 확률로 알려 주는 1차 확인 도우미입니다. "
             "건강검진 후 판독 결과를 기다리는 동안 병원 방문이 필요한지 판단하는 데 참고할 수 있습니다.")
    st.markdown("- **데이터**: BreastMNIST (MedMNIST, 유방 초음파 780장) · https://medmnist.com\n"
                "- **모델**: MobileNetV2 전이학습 (96×96 · 3채널 · 0~1)\n"
                "- **시험 정확도**: 84.6% (전부 양성으로 찍을 때 73.1%)\n"
                "- **한계**: 시험 사진의 악성 42장 중 9장을 놓쳤습니다. 결과가 낮음이어도 증상이 있으면 꼭 진료를 받으세요.")