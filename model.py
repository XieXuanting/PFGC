from __future__ import print_function, division
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module

class GNNLayer(Module):
    def __init__(self, in_features, out_features):
        super(GNNLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        torch.nn.init.xavier_uniform_(self.weight)
    def forward(self, features, adj, active=True):
        support = torch.mm(features.float(), self.weight)
        output = torch.spmm(adj.float(), support)
        return output

class AGNN(nn.Module):
    def __init__(self, n_enc_1, n_input, n_z, r=8, dropout=0.4):
        super(AGNN, self).__init__()
        # GCN for inter information
        self.gnn_1 = GNNLayer(n_input, n_enc_1)
        self.gnn_2 = GNNLayer(n_enc_1, n_z)
        self.drop1 = nn.Dropout(dropout)
        self.decoderDNN = DNN(n_z, n_enc_1, n_input)
        self.dropout = dropout
        if r == 0:
            pass
        else:
            self.weight1 = Parameter(torch.FloatTensor(n_z, int(n_z/r)))
            torch.nn.init.xavier_uniform_(self.weight1)
            self.weight2 = Parameter(torch.FloatTensor(int(n_z/r), n_z))
            torch.nn.init.xavier_uniform_(self.weight2)
        self.r = r
    def forward(self, x, adj):
        # low-pass Module
        h = self.gnn_1(x, adj)
        h = F.relu(h)
        h = self.gnn_2(h, adj)
        if self.r == 0:
            s=0
        else:
            #h_bar = self.decoderDNN(x, self.dropout)
            z_c = torch.mean(h, dim = 0, keepdim=True)
            s = torch.mm(z_c,self.weight1)
            s = F.relu(s)
            s = torch.sigmoid(torch.mm(s,self.weight2))
            h = h*s
        h_bar = self.decoderDNN(h, self.dropout)
        return h, h_bar, s

'''
class DNN(nn.Module):

    def __init__(self, n_enc, n_input, n_z, dropout2=0.2):
        super(DNN, self).__init__()
        self.fcn1 = nn.Linear(n_input, n_enc)
        self.fcn2 = nn.Linear(n_enc, n_z)
        self.dropout = dropout2

    def forward(self, x):
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.fcn1(x))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.fcn2(x))
        return x
'''
class DNN(nn.Module):
    def __init__(self, n_z, n_enc, n_input):
        super(DNN, self).__init__()
        self.fcn1 = nn.Linear(n_z, n_enc)
        self.fcn2 = nn.Linear(n_enc, n_input)
    def forward(self, x, dropout=0.2):
        x = F.dropout(x, dropout, training=self.training)
        x = F.relu(self.fcn1(x))
        x = F.dropout(x, dropout, training=self.training)
        x = F.relu(self.fcn2(x))
        return x
