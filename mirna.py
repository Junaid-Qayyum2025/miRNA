
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv
from torch_geometric.data import Data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
import shap
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

### ------------------ CONFIG ------------------ ###
SEED = 42
LR = 1e-3
EPOCHS = 150
PATIENCE = 15
BATCH = 32
HEADS = 8
HIDDEN = 64
DROPOUT = 0.25

torch.manual_seed(SEED)
np.random.seed(SEED)

### ------------------ LOAD DATA ------------------ ###

miRNA = pd.read_csv("data/miRNA_expression.csv", index_col=0)
mRNA = pd.read_csv("data/mRNA_expression.csv", index_col=0)
clinical = pd.read_csv("data/clinical.csv", index_col=0)
edges = pd.read_csv("data/edges.csv")   # columns: source,target (miRNA->mRNA)

y = clinical["label"].astype(int)

### ------------------ TRAIN / TEST SPLIT ------------------ ###
X_train, X_test, y_train, y_test = train_test_split(
    miRNA, y, test_size=0.2, stratify=y, random_state=SEED
)

### ------------------ PREPROCESS + SMOTE ------------------ ###
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

sm = SMOTE(random_state=SEED)
X_train_sm, y_train_sm = sm.fit_resample(X_train_scaled, y_train)

### ------------------ BUILD GRAPH ------------------ ###
node_features = pd.concat([miRNA, mRNA], axis=1)  # joint embedding input
node_features = torch.tensor(node_features.values, dtype=torch.float)

# map nodes to numeric IDs
node_map = {n: i for i, n in enumerate(node_features.index)}

edge_index = torch.tensor(
    [[node_map[src], node_map[tgt]] for src, tgt in zip(edges.iloc[:,0], edges.iloc[:,1])]
).T

### ------------------ GAT MODEL ------------------ ###
class GATClassifier(nn.Module):
    def __init__(self, in_dim, hid, heads, dropout):
        super().__init__()
        self.g1 = GATv2Conv(in_dim, hid, heads=heads, dropout=dropout)
        self.g2 = GATv2Conv(hid*heads, hid, heads=heads, dropout=dropout)
        self.fc = nn.Linear(hid*heads, 2)

    def forward(self, x, edge):
        x = torch.relu(self.g1(x, edge))
        x = torch.relu(self.g2(x, edge))
        return self.fc(x)

model = GATClassifier(node_features.shape[1], HIDDEN, HEADS, DROPOUT)
opt = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

graph = Data(x=node_features, edge_index=edge_index)

### ------------------ TRAIN ------------------ ###
best_loss, patience = 1e9, 0

for epoch in tqdm(range(EPOCHS)):
    model.train()
    opt.zero_grad()
    out = model(graph.x, graph.edge_index)
    loss = criterion(out[:len(y_train_sm)], torch.tensor(y_train_sm))
    loss.backward()
    opt.step()

    if loss < best_loss:
        best_loss = loss
        patience = 0
        torch.save(model.state_dict(), "best_gat.pt")
    else:
        patience += 1

    if patience > PATIENCE:
        break

### ------------------ TEST ------------------ ###
model.load_state_dict(torch.load("best_gat.pt"))
model.eval()

out = model(graph.x, graph.edge_index).detach().numpy()
pred = np.argmax(out[len(X_train_sm):len(X_train_sm)+len(X_test)], axis=1)
proba = out[len(X_train_sm):len(X_train_sm)+len(X_test), 1]

print("\n### Test Metrics ###")
print("AUC:", roc_auc_score(y_test, proba))
print("ACC:", accuracy_score(y_test, pred))
print("F1:", f1_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall:", recall_score(y_test, pred))

### ------------------ SHAP Explainability ------------------ ###
explainer = shap.DeepExplainer(model, graph.x)
shap_values = explainer.shap_values(graph.x)
shap.summary_plot(shap_values, feature_names=list(node_features.columns))
