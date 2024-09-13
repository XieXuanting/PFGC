from __future__ import print_function, division
from sklearn.cluster import KMeans
from torch.optim import Adam
from utils import *
from model import *
import argparse
import numpy as np
import datasets
from dataset_loader import DataLoader
from sklearn.metrics.pairwise import cosine_similarity
from HeterophilicGraph import normalize_matrix, construct_heterophilic_graph
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=200, help='Number of epochs to train.')
parser.add_argument('--learning_rate', type=float, default=1e-3, help='Initial learning rate.')
parser.add_argument('--weight_decay', type=float, default=1e-6, help='the value of weight decay.')
parser.add_argument('--kk', type=int, default=5, help='high-order structural information')
parser.add_argument('--embedDim', type=int, default=64, help='Dim of embedding.')
parser.add_argument('--hiddenDim', type=int, default=256, help='Dim of hidden layer.')
parser.add_argument('--dataset', type=str, default='cora', help='type of dataset.')
parser.add_argument('--device', type=int, default=0, help='Train on which gpu.')
parser.add_argument('--beta1', type=float, default=0.1, help='Trade-off parameter.')
parser.add_argument('--beta2', type=float, default=1.0, help='Trade-off parameter.')
parser.add_argument('--mu', type=float, default=0.4, help='Trade-off parameter.')
args = parser.parse_args()

def target_distribution(q) :
    weight = q ** 2 / q.sum(0)
    return (weight.t() / weight.sum(1)).t()

def soft_assignment(embeddings, n_clusters, alpha=1) :
    set_seed(42)
    kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=42).fit(embeddings.data.cpu().numpy())
    cluster_layer = Parameter(torch.Tensor(n_clusters, 20))
    cluster_layer.data = torch.tensor(kmeans.cluster_centers_).cuda()
    q = 1.0 / (1.0 + torch.sum(torch.pow(embeddings.unsqueeze(1) - cluster_layer, 2), 2) / alpha)
    q = q.pow((alpha + 1.0) / 2.0)
    q = (q.t() / torch.sum(q, 1)).t()
    return q

def get_global_f(L_low, L_high, device):
    lambdas_low, eigenvecs_low = np.linalg.eigh(L_low)
    lambdas_high, eigenvecs_high = np.linalg.eigh(L_high)
    lambdas_low = torch.tensor(lambdas_low)
    lambdas_high = torch.tensor(lambdas_high)
    eigenvecs_low = torch.tensor(eigenvecs_low).to(device)
    eigenvecs_high = torch.tensor(eigenvecs_high).to(device)
    lp_eigen = torch.exp(1-lambdas_low)
    lp_eigen = (lp_eigen-min(lp_eigen))/(max(lp_eigen)-min(lp_eigen))
    hp_eigen = torch.exp(lambdas_high)
    hp_eigen = (hp_eigen-min(hp_eigen))/(max(hp_eigen)-min(hp_eigen))
    lp =torch.diag(lp_eigen).to(device)
    hp = torch.diag(hp_eigen).to(device)
    x_l = torch.mm(lp, eigenvecs_low.T)
    x_l = torch.mm(eigenvecs_low, x_l)
    x_h = torch.mm(hp, eigenvecs_high.T)
    x_h = torch.mm(eigenvecs_high, x_h)
    return x_l, x_h



def compute_Hs(S, S_bar, device) :
    I = np.eye(S.shape[0])
    S = S + I
    S1 = normalize_matrix(S)
    L = I - S1
    Sm = normalize_matrix(S_bar)
    Lsm = I - Sm
    lp, hp = get_global_f(L, Lsm, device)
    hp = (2/3)*Lsm
    hp = torch.from_numpy(hp).to(device)
    return lp, hp

def go_run(X, A, device, jd = 0.001) :
    num_data = A.shape[0]
    for i in range(num_data):
        A[i][i] = 0
    Scos=cosine_similarity(X,X)
    Acos = cosine_similarity(A, A)
    S = Acos * Scos
    S = S*S
    S[S < jd] = 0
    S[S > jd] = 1
    for i in range(num_data):
        S[i][i] = 0
    K = create_W(X)
    S_bar = construct_heterophilic_graph(K, A, steps=2)
    S_bar = normalize_matrix(S_bar)
    S_bar = A_final(S_bar, nbs=S.shape[0])
    for i in range(num_data):
        S_bar[i][i] = 0
    lf, hf= compute_Hs(S, S_bar, device)
    return lf, hf

def sce_loss(x, y, alpha=2) :
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)
    loss = (1 - (x * y).sum(dim=-1)).pow_(alpha)
    loss = loss.mean()
    return loss
def A_final(S, nbs=50.0) :
    S[S < (1 / nbs)] = 0
    S[S >= (1 / nbs)] = 1
    S[S > 0] = 1
    S = S.T + S
    S[S >= 1] = 1
    S[S < 1] = 0
    return S

def create_W(x, order=1) :
    S = cosine_similarity(x, x)
    S = (S + 1.) / 2
    S = S - np.eye(N=x.shape[0])
    S = normalize_matrix(S)
    return S

def normalize_matrix(A, eps=1e-12):
    D = np.sum(A, axis=1) + eps
    D = np.power(D, -0.5)
    D[np.isinf(D)] = 0
    D[np.isnan(D)] = 0
    D = np.diagflat(D)
    A = D.dot(A).dot(D)

    return A


device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")


if args.dataset in ['Actor', 'Chameleon', 'Squirrel']:
    if args.dataset == 'Actor':
        data = datasets.load_dataset('film')
    else:
        data = datasets.load_dataset(args.dataset.lower())
    data.num_edges = data.edge_index[0].numpy().shape[0]
else:
    data = DataLoader(args.dataset.lower())
X = np.array(data.x)
y = np.array(data.y)

A = sp.coo_matrix((np.ones(data.num_edges), (data.edge_index[0].numpy(), data.edge_index[1].numpy())),
                  shape=(data.num_nodes, data.num_nodes))
A = A.toarray()
n_node, n_input = A.shape[0], X.shape[1]
n_clusters = (y.max() + 1).item()
data = data.to(device)
adj = A.copy()
X_ = X.copy()

# normalized matrix
I = np.eye(adj.shape[0])
A_2 = A.copy()
A_2 = A_2 + I
adj = adj + I
adj = normalize_matrix(adj)
adj = torch.from_numpy(adj)
adj_1 = adj
X = torch.from_numpy(X)
adj = adj.to(device)
adj_1 = adj_1.to(device).float()
X = X.to(device).float()
kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=42)




topology_s = high_order(args.kk, adj_1)
lf, hf = go_run(X_, A, device)
filter = (1-args.mu)*lf + args.mu*hf
set_seed(42)
gcn_sc = None
best_acc = 0.
best_nmi = 0.
best_emb = None
best_epoch = 0
sim_loss_list = []


model = AGNN(args.hiddenDim, n_input=n_input, n_z=args.embedDim).to(device)
optimizer = Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

print("Begin training!")
for epoch in tqdm(range(args.epochs+1)):
    embed, embed_bar, s = model(X,filter)
    q = soft_assignment(embed, data.num_classes)
    p = target_distribution(q)
    M = (q + p) / 2
    loss_self = F.kl_div(q.log(), M, reduction='batchmean')
    loss_self += F.kl_div(p.log(), M, reduction='batchmean')
    if epoch % 1 == 0:
        y_pred = torch.argmax(q, 1).cpu().numpy()
        acc_cur, nmi_cur = eva(y, y_pred, str(epoch))
        if best_acc < acc_cur:
            best_acc = acc_cur
            best_emb = embed
            best_nmi = nmi_cur
    gcn_sc = embedding2similarity(embed)
    fs_loss = sce_loss(embed_bar.float(), X.float())
    ts_loss = F.mse_loss(gcn_sc, topology_s)
    loss = fs_loss + args.beta1 * ts_loss + args.beta2 * loss_self
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print('acc: {}, nmi: {}'.format(best_acc, best_nmi))