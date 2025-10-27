import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split


# === 1. 데이터셋 정의 ===
class EgoRiskDataset(Dataset):
    def __init__(self, jsonl_path):
        self.data = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                self.data.append(entry)

        self.risk2id = {"safe": 0, "caution": 1, "danger": 2}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        relative_depth = torch.tensor(item["relative_depth"], dtype=torch.float32).unsqueeze(0)
        distance = torch.tensor(item["distance"], dtype=torch.float32).unsqueeze(0)

        # 간단한 정규화
        relative_depth_norm = relative_depth / 1.0
        distance_norm = distance / 300.0

        risk_label = self.risk2id[item["risk_level"]]

        return {
            "relative_depth": relative_depth_norm,
            "distance": distance_norm,
            "risk_label": torch.tensor(risk_label),
        }


# === 2. 모델 정의 ===
class EgoRiskModel(nn.Module):
    def __init__(self, num_risk_levels):
        super().__init__()
        self.risk_classifier = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, num_risk_levels)
        )

    def forward(self, relative_depth, distance):
        x = torch.cat([relative_depth, distance], dim=1)
        return self.risk_classifier(x)


# === 3. 클래스 불균형 보정용 가중치 계산 ===
def compute_class_weights(jsonl_path, risk2id):
    class_counts = {k: 0 for k in risk2id.keys()}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            risk = json.loads(line)["risk_level"]
            class_counts[risk] += 1

    total = sum(class_counts.values())
    print("📊 클래스별 샘플 수:", class_counts)

    class_weights = []
    for cls in sorted(risk2id, key=risk2id.get):
        count = class_counts[cls] or 1
        class_weights.append(total / count)
        #class_weights.append(total / (num_classes * count))

    return torch.tensor(class_weights, dtype=torch.float32)


# === 4. 학습 루프 ===
def train_model(jsonl_path, epochs=10, batch_size=16, lr=1e-4, val_ratio=0.1):
    dataset = EgoRiskDataset(jsonl_path)
    class_weights = compute_class_weights(jsonl_path, dataset.risk2id)

    # Train/Validation split
    indices = list(range(len(dataset)))
    train_indices, val_indices = train_test_split(indices, test_size=val_ratio, random_state=42)

    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=batch_size)

    model = EgoRiskModel(num_risk_levels=len(dataset.risk2id))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for batch in train_loader:
            depth = batch["relative_depth"].to(device)
            dist = batch["distance"].to(device)
            labels = batch["risk_label"].to(device)

            optimizer.zero_grad()
            outputs = model(depth, dist)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        print(f"[Epoch {epoch+1}/{epochs}] Train Loss: {total_loss/len(train_loader):.4f} | Acc: {train_acc:.4f}")

        # === Validation ===
        model.eval()
        val_correct, val_total, val_loss = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                depth = batch["relative_depth"].to(device)
                dist = batch["distance"].to(device)
                labels = batch["risk_label"].to(device)

                outputs = model(depth, dist)
                val_loss += criterion(outputs, labels).item()
                val_correct += (outputs.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total
        print(f"📊 [Val] Loss: {val_loss/len(val_loader):.4f} | Acc: {val_acc:.4f}")

    # Save the model
    torch.save({
        "model_state_dict": model.state_dict(),
        "risk2id": dataset.risk2id
    }, "ego_risk_model_combined.pth")
    print("✅ 모델 저장 완료: ego_risk_model_combined.pth")

    return model


# === 5. 실행 ===
if __name__ == "__main__":
    jsonl_path = "midas_relation_dataset_CombinedDepthDistance.jsonl"
    train_model(jsonl_path, epochs=10, batch_size=16)
