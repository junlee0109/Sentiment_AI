# sentiment_ai_app.py

import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# =========================
# 1. 학습 데이터 준비
# =========================

train_sentences = [
    "오늘 기분 진짜 좋아",
    "완전 행복한 하루야",
    "이 영화 너무 재밌다",
    "고마워 정말 행복해",
    "기분 최고다",
    "웃음이 절로 나온다",

    "오늘 정말 최악이야",
    "기분이 우울하다",
    "짜증나 미치겠어",
    "진짜 화난다",
    "별로였어",
    "최악의 경험이야"
]

train_labels = [
    "긍정", "긍정", "긍정", "긍정", "긍정", "긍정",
    "부정", "부정", "부정", "부정", "부정", "부정"
]

# =========================
# 2. 벡터화 + 모델 학습
# =========================

vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(train_sentences)

model = MultinomialNB()
model.fit(X_train, train_labels)

# =========================
# 3. Streamlit UI
# =========================

st.set_page_config(page_title="감정 분석 AI", page_icon="🧠", layout="centered")

st.title("🧠 감정 분석 AI")
st.write("문장을 입력하면 **긍정 / 부정** 여부를 분석해주는 간단한 AI입니다.")

st.markdown("---")

# 입력창
user_text = st.text_area(
    "문장을 입력하세요",
    placeholder="예: 오늘 기분 너무 좋다"
)

if st.button("감정 분석하기"):
    if user_text.strip() == "":
        st.warning("문장을 입력해주세요!")
    else:
        # 입력 문장 벡터화
        X_test = vectorizer.transform([user_text])
        prediction = model.predict(X_test)[0]

        # 출력
        if prediction == "긍정":
            st.success("😊 결과: **긍정**으로 분석되었습니다!")
        else:
            st.error("😠 결과: **부정**으로 분석되었습니다!")

st.markdown("---")
st.caption("Machine Learning Model: Naive Bayes | Data: 예제 감정 문장 | Library: scikit-learn")
