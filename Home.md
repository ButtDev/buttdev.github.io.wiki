Welcome to the buttdev.github.io wiki!

# Day1
## 17. tensor 🥇
## 18. device, dtype 🥇
## 20. reshape 🥇
## 26. sum, mean, max, min 🥇
## 34. 머신러닝 학습절차 🥇
데이터 전처리, 데이터 클리닝, 데이터 분석(특징 추출), 형태 변환
## 35. 머신러닝 학습절차 🥇
* 모델 개선
필요에 따라 하이퍼파라미터(모델의 설정값) 튜닝, 데이터 확장, 알고리즘 변경 등을 통해 모델 성능을 향상
* 예측 및 적용
배포 -> 예측(추론,  inference)

## 37. 🥇

## 46. 심층신경망 개요 🥇

## 48. 🥇
* input : 2D tensor 로 입력 받는다. (sample, features)
* output :

## 49. 🥇
## 50. 🥇
* 활성화 함수는 문제에 따라 다름
* 회귀문제 : 활성화 함수 없이 가중합을 그대로 출력
* 이진분류 : 시그모이드
* 다중 클래스 분류 : 소프트맥스
## 55 w, b 조정 🥇
* 미분을 이용
* 학습률(eta) 는 아주작은 소수
## 57 역전파 🥇
* 미분계산을 효율적으로 한다
## 59 활성화 함수 🥇
목적 2가지
1. 은닉층에서의 사용 : 모델에 비선형성 부여(비선형 활성화 함수)
2. 출력층에서의 사용 : 출력의 형태를 레이블에 맞게 변환

교안에서는 ReLu 수준에서 사용

# Day2
## 69.🥇
* 경사하강법 -> 최적화 도구
* 배치 : n 개 데이터를 한번에 모두 사용해서 1회 업데이트
epoch : n 개 데이터를 한번에 모두 사용
학습데이터에 대해서 안정적, 실제 데이터에 대해서는 잘 동작하지 않을 수 있음(표현력은 올라가나 일반화는 떨어짐)
n 개 데이터를 활용하기 때문에 계산 비용이 높아지고, 메모리 요구 사항이 증가 됨
* 확률적 경사 하강법
1개 데이터를 1회 업데이트 (epoch 기준 n 회 업데이트)
1개 데이터는 랜덤으로 선정
수렴이 불안정함
* 미니배치
n 개보다 훨씬 적은 m(batch size) 개를 선정 후 업데이트
m 설정의 고민이 필요
## 73 - 78 🥇
## 70. 옵티마이저 (최적화 도구) 🥇
* 파라미터를 업데이트
* 학습률 조정
* 추가 옵션 지원
* `목적 : GD (gradient decent) 를 개선, 극소를 벗어날 수 있도록`
1. 모멘텀 추가 : 누적치를 사용하여 극소 탈출
2. 적응형 학습률 : 기울기(미분값)에 따라 learning rate 을 조절

우리는 ADAM 을 사용

## 78. 🥇
* shuffle
train : 적용

test :  무관
* droplast
train : 선택 (마지막 배치의 크기가 작다면 drop)

test : x (실제 테스트에서 버리면 안됨, 선택하지 않음)

## 79
## 80 실습

## 47
* nn.Linear (torch 에서의 은닉층)

## 85 🥇
* 회귀 문제
출력 뉴런 갯수 : 몇개 결과를 취할 건가? (1개 선형, 여러개 다중 출력)
* 이진 분류
출력 뉴런 갯수 : 이진 분류 1, 다중 분류는 클래스 수
손실 함수 는 케이스에 따라 선택

## 86 🥇

## 91, 92 🥇
* 과대 적합 : 학습 데이터에서는 높은 정확도를 보이지만, 평가 데이터나 학습하지 않은 데이터에 대해선 성능이 저하
주요 원인은 : 데이터의 부족(경제적인 문제 등으로 간단하지만 실적용이 어려울 수 있음), 모델의 복잡성

## 92 🥇
과제 적합 완화
* 학습 데이터 수집은 최후의 보루
* dropout
* 정칙화 : 아주 보편적인 overfit 대응 법 (w 제어)
* eopch 제어 (torch 에서는 미제공)
* 앙상블 : 편향된 합습을 줄임, ML 에서 주로 사용

## 93
* bias : location 을 잘못 예측, 다른 값을 예측(중심을 벗어난 값)
* variance : dataset 마다 결과 편차가 큼

## 95. dropout 🥇
학습 과정에서 무작위로 뉴런을 일시적으로 제거하는 방식으로 작동
학습시와 평가시의 동작이 다른 모듈

## 98 - 99. Batch Normalization (객관식) 🥇
* 평균이 0 표준편차가 1 이하인 범위로 변경
=> 이상치의 합습효과를 줄여줌
* 중심을 0 으로 이동시킨 후 약간 우측으로 이동시켜 outlier 제거

## 102. 정칙화 🥇
모델의 성능을 일반화, w 의 크기를 적적한 크기로 최대치를 유지시켜 제어

w 의 절대값으 크기를 제어하는 목적으로 사용(overfit, underfit 을 막음)

torch 에서는 유사한 성능을 가지는 weight decay 를 사용 (SGD 에서는 거의 동일)

## 103. early stopping
테스트의 loss 가 줄지 않는 경우 epoch 를 조기종료하여 overfitting 을 막음

model checkpoint 와 함께 사용해서  patience 를 줄일 수 있음

## 105. CNN 🥇 
이미지를 DNN 으로 푸는것은 적합하지 않다.

신경망이 데이터의 공간적 구조를 인식하고, 이를 기반으로 특징을 학습할 수 있도록 설계 : 시각 데이터 처리에 탁월

* Covolutional Layer : 특징 추출
* Pooling Layer : 특징 추출
* Fully Connected Layer : 분류기(Decision Making)

## 106. 합성곱 층 🥇 
입력에 필터(혹은 커널)를 적용하여 합성곱 연산을 수행 => 특징 맵 생성

## 107. 합성곱 예제

## 109. 패딩, CNN 의 입력과 출력의 크기를 동일하게 만들어 학습 횟수를 늘릴 수 있음

## 110. stride 특징을 축소시키겠다는 의미 (하지만 보통 축소는 pulling layer 통해 달성)

## 111. 특징 맵 크기 계산 🥇 
(b, c, h, w) -> conv -> (b, c', h', w')

내부적으로 생기는 채널의 갯수는 :  i.c * o.c

예를 들어 (1, 3, 5, 5) 의 인풋 (1, 4, 3, 3)  의 아웃풋이 있을때 내부 채널은 3 * 4 = 12 개임

![image](https://github.com/user-attachments/assets/b22f552f-3855-4850-9aeb-fa1760d8112e)

# Day3

## 114. 풀링 층 🥇 
* overfitting 을 줄이는 방법으로 stride 를 주거나,  활성화 함수 를 씀(선호)

* pooling 층 : CNN 의 w,h 를 줄여 계산 복잡도를 줄이고, 과적합 방지한다.

## 115 풀링 층 예시

3x3 을 연속으로 쓰는게, 5x5 를 쓰는것과 비교하여 결과는 비슷하나 연산량이 줄어 들어 선호함

## 117
Feature Extractor ->  의사결정

C R P C R P -> L R L

Conv Relu Pooling Linear

## 113. conv2d

주요 param

## 116 maxPool2d

kernel 2 stride 2 를 사용하면 width, height 를 절반으로 줄여 면적은 1/4 로 줄어듦

pool 에서 padding 의 목적은 출력의 크기를 맞추기 위함 (잘 쓰지 않음)

## 시험 팁 💯 
05-010 의 param 확인하여 갯수가 동일해야 함

05-001, 05-002 다시 해 볼 것

## 123, 124, 125, 126. 🥇 

## 147. 초해상도 (upscaling)
* algorithm : 단순 보간
* dl : 디테일 추가 (왜곡 발생 가능)

## 157. GAN
작은이미지만 생성 가능
embed, upscaler, 이상탐지

## 156. Diffusion
큰 이미지를 못만들었지만, 지금은 가능

VAE 사용을 통해 큰 이미지 생성 가능 => Stable diffusion

# 순차적 데이터 : 현재를 이해하기 위해 과거 또는 미래 데이터가 필요(영향)

## 161. 테스트 데이터 전처리 🥇 

* DNN 증강 x
* CNN 증강 o
* RNN +  Transformer : text 데이터는 task 별 증강
1. 토큰화
2. 정수화
3. 데이터 증강(패딩)
![image](https://github.com/user-attachments/assets/6a7b792d-d924-47a5-a733-14ca84fd591a)

## 162. 한국어는 학습이 어렵다.

## 164. 형태소 분석도 현재로선 효율적이지 않다.

## 165. tokenizer

## 166. embedding 🥇🥇

벡터화 :  (batch, sec, feature) 전달시 feature 를 벡터화해서 의미 있는 정보를 전달해보자.

a whole new world (1, 2, 3, 4) : 2, 4 어느 정도 big, world 등의 문맥적인 유사성이 있으니 묶어보자는 시도.

토큰을 벡터화를 해볼건데, 원핫(?) 인코딩이 의미가 없더라, 무식한 방법인 (뭔지 모르겠지만) 학습을 시키면 의미 있는 관계를 형성해 줄 것이다.

정수 < embed < one-hot

공통 의미를 추출한다기 보다는 부여한다고 보는게 맞는 듯 하다.

embedding : 단어를 표현하는 숫자의 조합

## 174. RNN 순환신경망

이전 결과를 다음에 사용할 경우 RNN 으로 구성한다.

* rnn 은 순전파(feed forward) 외 feed back 도 한다.
![image](https://github.com/user-attachments/assets/348056af-4c27-4316-84e1-37a6450a8881)

## 176. Vanilla RNN

tanh 는 기울기 소실과 폭발을 모두 완화

## 177. vanilla rnn 은 최근에 많이 사용되지 않음

## 178. LSTM 🥇
vanilla rnn 의 소실과 폭발(장기 의존성) 에 대한 해소법

오래 혹은 짧게 기억 할 정보를 조절

# Day 4

## 179.

LSTM 은 망각기 입력기 임시출력을 사용하여 기억할 정보를 조절

연산량이 많아 속도가 느리다 (현재의 hw 성능기준으로는 허용이 가능한 수준)

성능은 뛰어나다

## 180. RNN 에서의 역전파는?

rnn 에서는 시간 방향으로도 가야 한다 (BackPropagation Through Time)

## 181. rnn 은 시간이 특징

양방향 구조가 의미가 있다.

단층도 가능

## 182.

1. seq=1, cnn 구조 (rnn X)

2. one(dummy 가 추가로 들어갈 수 있음) to many, rnn
* 연상되는 단어, 이미지 캡션

3. many to one(many 가 될 수 있으나 선택하지 않는 다는 의미), rnn
* 감정분류 / 회귀

4. many to many (async)
* 기계번역, QA, Text
* 자기 회귀, Auto regressive

5. many to many (sync), tagging

* 3, 4, 5 는 Transformer 가 더 잘함

## 188. Transformer

encoder -> context -> decoder 구조에서, bottleneck 을 제거하고, encoder 이전의 원본값을 참조(Attention)

## 194. s2s + attention

* query : decoder 의 출력 (출력과 유사한 녀석이 누구인지 query)
* key : encoder 의 출력 (원본, 유사성 비교시)
* value : encoder 의 출력 (원본, 데이터 가공시)

## 200. Transformer

rnn 과 달리 정보를 순차적으로 처리하지 않기 때문에, 순서 정보 제공을 위해 Positional Encoding 사용

## 201. Transformer 구조

![image](https://github.com/user-attachments/assets/cd2ef980-eb93-405a-8258-6d474492a072)

## 198. Multi-Head-Attention, 표현력 증가, 비용도 증가

## 202. Position-wise Feed-Forward Network

## 204. 관계만 있는 attention 에 순서를 제공(Positional Encoding)

## 211. GPT (Generative Pre-trained Transformer) 장점

In-Context Learning : attention 비용이 지수적으로 커진다.(단점)

## 221. LangChain 🥇 

## 226. LCEL(LangChain Expression Language) 🥇 

* Runnable 프로토콜 : runnable interface 구현

## 239.

* 제로샷 : 답없이 질문 답 형태의 포멧을 제공해서 답변 형식 유도
* 원샷 : 질답이 하나 있는 형태
* 퓨샷 : 예시를 여러개 주어 유도

## 240. LangChain, temperature 🥇

temperature 가 1 이면 예측값 그대로
0 에 가까우면 변동성 줄어듦
1 보다 크면 변동성이 커져 예측하지 않은 값을 줄 확률이 증가

## 241. 243. 출력 파서 🥇 

llm pipeline 에 AIMessage 형태로 전달

# Day5

## 252. RAG (Retrieval-Augmented Generation)

정보 검색을 통해 incontext 를 증가 시켜, 예측을 효율화 한다.

## 266. RAG - Vector Store 🥇

## 281. RAG - Agent

* rag 는 query 와 llm 사이에 저장소가 있고, 저장소 검색을 전제로 함
* agent 는 query 이후에 agent 가 있어서, 저장소를 포함한 다양한 도구를 사용할 수 있음

## Agent 실습

## 294. RAG 평가 : Faithfulness - 주어진 문맥(context) 에 기반한 답변인가?

## 298. RAG 평가 : Response Relevancy - 충실한 답변을 하고 있는가?

## 301. RAG 평가 : Context Recall - ?

## 304. RAG 평가 : Precision - 덜 틀리는가? 유사도 계산이 올바로 되었는가? (임베딩, 유사도)

## 311. Fine-Tuning : 지식 증류

## 312. PEFT : llm 을 작은 크기의 추가 매개변수를 사용하여 효율적으로 튜닝

## 314. PEFT

변수를 학습시키는 경우 원본 모델의 특성이 소실 될 수 있다.

원본이 있는 경우 다음과 같은 해결책이 있다.
1. 원본 데이터 분포 손실
2. 원본 데이터 일부 남긴다?