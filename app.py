import yfinance as yf
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
import math

# ==========================================
# 1. 데이터 가져오기 및 전처리
# ==========================================
def get_bitcoin_data():
    # 1년치 비트코인 데이터 가져오기 (interval='1d'로 변경: 데이터 개수 확보 위함)
    df = yf.download('BTC-USD', period='1y', interval='1d')
    
    # 'Close' 가격만 사용
    data = df[['Close']].values
    
    # 데이터 정규화 (0~1 사이로 변환)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    return scaled_data, scaler

# 시계열 데이터를 Transformer 입력 형태(Window 방식)로 변환
def create_sequences(data, seq_length):
    xs, ys = [], []
    # 데이터: [0, 1, 2, ... ] 가 있을 때
    # 입력(x): 0~9일치, 정답(y): 10일째 가격이 9일째보다 올랐나?(1) 내렸나?(0)
    for i in range(len(data) - seq_length - 1):
        x = data[i:(i + seq_length)]
        
        # 정답 라벨링: (내일 종가) > (오늘 종가) 이면 1, 아니면 0
        current_close = data[i + seq_length - 1] # 윈도우의 마지막 날
        next_close = data[i + seq_length]        # 예측할 다음 날
        
        y = 1 if next_close > current_close else 0
        
        xs.append(x)
        ys.append(y)
        
    return np.array(xs), np.array(ys)

# ==========================================
# 2. Transformer Encoder 모델 정의
# ==========================================
"""
목적: Transformer는 순서를 모르니까, 데이터에 "순서 정보"를 문신처럼 새겨주는 역할입니다.

원리: 그냥 1, 2, 3을 더하면 값이 망가지니까, sin/cos 파동을 이용해서 은은하게 순서 표시를 남깁니다.

결론: 이 코드는 Transformer 논문에서 나온 공식 같은 코드입니다. 수학적으로 이해하려 하지 마시고, "아, 순서 정보를 더해주는 부품이구나" 하고 그냥 복사해서 쓰시면 됩니다.
"""
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        # 1. 'pe'라는 빈 도화지를 만듭니다. (최대 max_len개 순서까지 커버 가능)
        pe = torch.zeros(max_len, d_model)

        # 2. 0번, 1번, 2번... 순서(position)를 만듭니다.
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # 3. (수학 공식) sin, cos 주기를 다르게 설정하기 위한 계산입니다. 
        # (시계의 초침, 분침, 시침이 속도가 다른 것처럼 다양한 속도의 파동을 만듭니다.)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # 4. 짝수 자리엔 sin 곡선, 홀수 자리엔 cos 곡선 패턴을 그려 넣습니다.
        # 이렇게 하면 모든 위치(1번, 2번...)마다 절대 겹치지 않는 고유한 무늬가 생깁니다.
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        # 5. 이걸 나중에 쓰려고 'pe'라는 이름으로 저장해둡니다.
        self.register_buffer('pe', pe)

    def forward(self, x):
        # [실행 단계]
        # 데이터(x)가 들어오면, 아까 만든 위치 무늬(self.pe)를 그대로 더해줍니다(+)
        # 이제 데이터 x는 "자기가 몇 번째인지"를 알게 되었습니다!
        return x + self.pe[:x.size(0), :]

class CryptoTransformer(nn.Module):
    def __init__(self, input_dim=1, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super(CryptoTransformer, self).__init__()
        
        # 1. 입력을 d_model 차원으로 뻥튀기 (Embedding 역할)
        self.input_linear = nn.Linear(input_dim, d_model)
        print(f"# CryptoTransformer self.input_linear: {input_dim.shape} -> {d_model.shape}")
        
        # 2. 위치 정보 주입 (Positional Encoding)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # 3. Transformer Encoder (핵심)
        encoder_layers = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        # 4. 출력층 (오를 확률 1개 값 출력)
        self.fc_out = nn.Linear(d_model, 1)
        self.sigmoid = nn.Sigmoid() # 확률값(0~1) 변환

    def forward(self, src):
        # src shape: [Batch, Seq_Len, Features] -> [Seq_Len, Batch, Features] (Transformer 요구사항)
        src = src.transpose(0, 1) 
        
        src = self.input_linear(src)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        
        # 인코더의 마지막 시점의 결과만 사용
        output = output[-1, :, :] 
        
        output = self.fc_out(output)
        return self.sigmoid(output)

# ==========================================
# 3. 실행 및 학습
# ==========================================

# 설정값
SEQ_LENGTH = 14  # 지난 14일(2주) 데이터를 보고 내일을 예측
BATCH_SIZE = 16
EPOCHS = 50
LR = 0.001

# 데이터 준비
data, scaler = get_bitcoin_data()
X, y = create_sequences(data, SEQ_LENGTH)

# Tensor 변환
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1) # shape 맞추기

# 데이터셋 분리 (80% 학습, 20% 테스트)
train_size = int(len(X_tensor) * 0.8)
train_data = TensorDataset(X_tensor[:train_size], y_tensor[:train_size])
test_data = TensorDataset(X_tensor[train_size:], y_tensor[train_size:])

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

# 모델 생성
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CryptoTransformer().to(device)
criterion = nn.BCELoss() # 이진 분류용 Loss (Binary Cross Entropy)
optimizer = optim.Adam(model.parameters(), lr=LR)

print(f"학습 시작 (Device: {device})...")

# 학습 루프
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(train_loader):.4f}")

# ==========================================
# 4. 예측 테스트
# ==========================================
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        output = model(X_batch)
        
        # 0.5 이상이면 상승(1), 미만이면 하락(0)
        predicted = (output >= 0.5).float()
        total += y_batch.size(0)
        correct += (predicted == y_batch).sum().item()

print(f"\n테스트 정확도: {100 * correct / total:.2f}%")

# 실제 오늘 기준 예측 (마지막 데이터 사용)
last_sequence = torch.tensor(data[-SEQ_LENGTH:], dtype=torch.float32).unsqueeze(0).to(device)
prediction = model(last_sequence).item()

print("------------------------------------------------")
print(f"모델 예측 결과 (확률): {prediction:.4f}")
if prediction >= 0.5:
    print(">> 결론: 내일 비트코인 가격은 [상승] 할 것으로 예측됩니다.")
else:
    print(">> 결론: 내일 비트코인 가격은 [하락] 할 것으로 예측됩니다.")