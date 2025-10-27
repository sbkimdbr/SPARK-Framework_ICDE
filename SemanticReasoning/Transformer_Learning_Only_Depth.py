import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split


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

        # distance-only 입력
        #distance = torch.tensor(item["distance"], dtype=torch.float32).unsqueeze(0)
        relative_depth = torch.tensor(item["relative_depth"], dtype=torch.float32).unsqueeze(0)
        # 정규화 (스케일은 기존과 동일)
        # distance_norm = distance / 300.0
        relative_depth_norm = relative_depth / 1.0
        risk_label = self.risk2id[item["risk_level"]]

        return {
            "relative_depth": relative_depth_norm,
            "risk_label": torch.tensor(risk_label),
        }


class EgoRiskModel(nn.Module):
    def __init__(self, num_risk_levels):
        super().__init__()
        self.risk_classifier = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, num_risk_levels)
        )

    def forward(self, distance):
        # distance만 사용
        risk_logits = self.risk_classifier(distance)
        return risk_logits


def compute_class_weights(jsonl_path, risk2id):
    class_counts = {cls: 0 for cls in risk2id.keys()}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            risk = entry["risk_level"]
            if risk in class_counts:
                class_counts[risk] += 1

    total = sum(class_counts.values())
    print("📊 [Weight] Risk 클래스별 샘플 수:", class_counts)

    class_weights = []
    for cls in sorted(risk2id, key=risk2id.get):
        count = class_counts[cls]
        if count == 0:
            print(f"⚠️ Warning: 클래스 '{cls}'의 샘플 수가 0입니다.")
            count = 1
        weight = total / count
        class_weights.append(weight)

    return torch.tensor(class_weights, dtype=torch.float32)


def train_model_distance_only(jsonl_path, epochs=5, batch_size=8, lr=1e-4, val_ratio=0.1):
    dataset = EgoRiskDataset(jsonl_path)
    class_weights = compute_class_weights(jsonl_path, dataset.risk2id)

    indices = list(range(len(dataset)))
    train_indices, val_indices = train_test_split(indices, test_size=val_ratio, random_state=42)

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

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
            risk_label = batch["risk_label"].to(device)

            optimizer.zero_grad()
            risk_logits = model(depth)
            loss = criterion(risk_logits, risk_label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (risk_logits.argmax(dim=1) == risk_label).sum().item()
            total += risk_label.size(0)

        acc = correct / total
        print(f"[Epoch {epoch+1}/{epochs}] Loss: {total_loss/len(train_loader):.4f} | Acc: {acc:.4f}")

        # Validation
        model.eval()
        val_correct, val_total, val_loss = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                depth = batch["relative_depth"].to(device)
                risk_label = batch["risk_label"].to(device)

                risk_logits = model(depth)
                loss = criterion(risk_logits, risk_label)

                val_loss += loss.item()
                val_correct += (risk_logits.argmax(dim=1) == risk_label).sum().item()
                val_total += risk_label.size(0)

        print(f"📊 [Validation] Loss: {val_loss/len(val_loader):.4f} | Acc: {val_correct/val_total:.4f}")

    torch.save({
        "model_state_dict": model.state_dict(),
        "risk2id": dataset.risk2id,
    }, "ego_risk_model_depth_only.pth")
    print("✅ 저장 완료: ego_risk_model_depth_only.pth")

    return model


if __name__ == "__main__":
    jsonl_path = "midas_relation_dataset_OnlyDepth.jsonl"  # distance, risk_level 필드 필요
    train_model_distance_only(jsonl_path, epochs=10, batch_size=8)
