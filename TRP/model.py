import torch
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree, softmax
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool, GlobalAttention, Set2Set
import torch.nn.functional as F
from loader import BioDataset
from dataloader import DataLoaderFinetune
from torch_scatter import scatter_add
from torch_geometric.nn.inits import glorot, zeros

class GINConv(MessagePassing):
    def __init__(self, emb_dim, aggr="add", input_layer=False):
        super(GINConv, self).__init__()
        self.mlp = torch.nn.Sequential(torch.nn.Linear(2 * emb_dim, 2 * emb_dim), torch.nn.BatchNorm1d(2 * emb_dim),
                                       torch.nn.ReLU(), torch.nn.Linear(2 * emb_dim, emb_dim))
        self.edge_encoder = torch.nn.Linear(9, emb_dim)
        self.input_layer = input_layer
        if self.input_layer:
            self.input_node_embeddings = torch.nn.Embedding(2, emb_dim)
            torch.nn.init.xavier_uniform_(self.input_node_embeddings.weight.data)
            self.input_proj = torch.nn.Linear(768, emb_dim)
        self.aggr = aggr

    def forward(self, x, edge_index, edge_attr, prompt=None, batch=None):
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        self_loop_attr = torch.zeros(x.size(0), 9)
        self_loop_attr[:, 7] = 1
        self_loop_attr = self_loop_attr.to(edge_attr.device).to(edge_attr.dtype)
        edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)
        edge_embeddings = self.edge_encoder(edge_attr)
        if self.input_layer:
            if x.dtype == torch.long or x.dtype == torch.int or x.dtype == torch.int64:
                x = self.input_node_embeddings(x.to(torch.int64).view(-1, ))
            else:
                x = self.input_proj(x)
            if prompt is not None:
                x = prompt.add(x, batch)
        return self.propagate(edge_index, x=x, edge_attr=edge_embeddings)

    def message(self, x_j, edge_attr):
        return torch.cat([x_j, edge_attr], dim=1)

    def update(self, aggr_out):
        return self.mlp(aggr_out)

class GCNConv(MessagePassing):
    def __init__(self, emb_dim, aggr="add", input_layer=False):
        super(GCNConv, self).__init__()
        self.emb_dim = emb_dim
        self.linear = torch.nn.Linear(emb_dim, emb_dim)
        self.edge_encoder = torch.nn.Linear(9, emb_dim)
        self.input_layer = input_layer
        if self.input_layer:
            self.input_node_embeddings = torch.nn.Embedding(2, emb_dim)
            torch.nn.init.xavier_uniform_(self.input_node_embeddings.weight.data)
        self.aggr = aggr

    def norm(self, edge_index, num_nodes, dtype):
        edge_weight = torch.ones((edge_index.size(1),), dtype=dtype,
                                 device=edge_index.device)
        row, col = edge_index
        deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        return deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

    def forward(self, x, edge_index, edge_attr):
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        self_loop_attr = torch.zeros(x.size(0), 9)
        self_loop_attr[:, 7] = 1
        self_loop_attr = self_loop_attr.to(edge_attr.device).to(edge_attr.dtype)
        edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)
        edge_embeddings = self.edge_encoder(edge_attr)
        if self.input_layer:
            x = self.input_node_embeddings(x.to(torch.int64).view(-1, ))
        norm = self.norm(edge_index, x.size(0), x.dtype)
        x = self.linear(x)
        return self.propagate(self.aggr, edge_index, x=x, edge_attr=edge_embeddings, norm=norm)

    def message(self, x_j, edge_attr, norm):
        return norm.view(-1, 1) * (x_j + edge_attr)

class GATConv(MessagePassing):
    def __init__(self, emb_dim, heads=2, negative_slope=0.2, aggr="add", input_layer=False):
        super(GATConv, self).__init__()
        self.aggr = aggr
        self.emb_dim = emb_dim
        self.heads = heads
        self.negative_slope = negative_slope
        self.weight_linear = torch.nn.Linear(emb_dim, heads * emb_dim)
        self.att = torch.nn.Parameter(torch.Tensor(1, heads, 2 * emb_dim))
        self.bias = torch.nn.Parameter(torch.Tensor(emb_dim))
        self.edge_encoder = torch.nn.Linear(9, heads * emb_dim)
        self.input_layer = input_layer
        if self.input_layer:
            self.input_node_embeddings = torch.nn.Embedding(2, emb_dim)
            torch.nn.init.xavier_uniform_(self.input_node_embeddings.weight.data)
        self.reset_parameters()

    def reset_parameters(self):
        glorot(self.att)
        zeros(self.bias)

    def forward(self, x, edge_index, edge_attr):
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        self_loop_attr = torch.zeros(x.size(0), 9)
        self_loop_attr[:, 7] = 1
        self_loop_attr = self_loop_attr.to(edge_attr.device).to(edge_attr.dtype)
        edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)
        edge_embeddings = self.edge_encoder(edge_attr)
        if self.input_layer:
            x = self.input_node_embeddings(x.to(torch.int64).view(-1, ))
        x = self.weight_linear(x).view(-1, self.heads, self.emb_dim)
        return self.propagate(edge_index, x=x, edge_attr=edge_embeddings)
    def message(self, edge_index, x_i, x_j, edge_attr):
        edge_attr = edge_attr.view(-1, self.heads, self.emb_dim)
        x_j += edge_attr
        alpha = (torch.cat([x_i, x_j], dim=-1) * self.att).sum(dim=-1)
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, edge_index[0])
        return x_j * alpha.view(-1, self.heads, 1)

    def update(self, aggr_out):
        aggr_out = aggr_out.mean(dim=1)
        aggr_out = aggr_out + self.bias
        return aggr_out

class GraphSAGEConv(MessagePassing):
    def __init__(self, emb_dim, aggr="mean", input_layer=False):
        super(GraphSAGEConv, self).__init__()
        self.emb_dim = emb_dim
        self.linear = torch.nn.Linear(emb_dim, emb_dim)
        self.edge_encoder = torch.nn.Linear(9, emb_dim)
        self.input_layer = input_layer
        if self.input_layer:
            self.input_node_embeddings = torch.nn.Embedding(2, emb_dim)
            torch.nn.init.xavier_uniform_(self.input_node_embeddings.weight.data)
            self.input_proj = torch.nn.Linear(768, emb_dim)
        self.aggr = aggr

    def forward(self, x, edge_index, edge_attr, prompt=None, batch=None):
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        self_loop_attr = torch.zeros(x.size(0), 9)
        self_loop_attr[:, 7] = 1
        self_loop_attr = self_loop_attr.to(edge_attr.device).to(edge_attr.dtype)
        edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)
        edge_embeddings = self.edge_encoder(edge_attr)
        if self.input_layer:
            if x.dtype == torch.long or x.dtype == torch.int or x.dtype == torch.int64:
                x = self.input_node_embeddings(x.to(torch.int64).view(-1, ))
            else:
                x = self.input_proj(x)
            if prompt is not None:
                x = prompt.add(x, batch)
        x = self.linear(x)

        return self.propagate(edge_index, x=x, edge_attr=edge_embeddings)
    def message(self, x_j, edge_attr):
        return x_j + edge_attr
    def update(self, aggr_out):
        return F.normalize(aggr_out, p=2, dim=-1)

class GNN(torch.nn.Module):
    def __init__(self, num_layer, emb_dim, JK="last", drop_ratio=0, gnn_type="gin"):
        super(GNN, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio
        self.JK = JK
        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")
        self.gnns = torch.nn.ModuleList()
        for layer in range(num_layer):
            if layer == 0:
                input_layer = True
            else:
                input_layer = False
            if gnn_type == "gin":
                self.gnns.append(GINConv(emb_dim, aggr="add", input_layer=input_layer))
            elif gnn_type == "gcn":
                self.gnns.append(GCNConv(emb_dim, input_layer=input_layer))
            elif gnn_type == "gat":
                self.gnns.append(GATConv(emb_dim, input_layer=input_layer))
            elif gnn_type == "graphsage":
                self.gnns.append(GraphSAGEConv(emb_dim, input_layer=input_layer))
    def forward(self, x, edge_index, edge_attr, prompt=None, batch=None):
        h_list = [x]
        for layer in range(self.num_layer):
            if isinstance(self.gnns[layer], GINConv) or isinstance(self.gnns[layer], GraphSAGEConv):
                h = self.gnns[layer](h_list[layer], edge_index, edge_attr, prompt, batch)
            else:
                h = self.gnns[layer](h_list[layer], edge_index, edge_attr)
            if layer == self.num_layer - 1:
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)
            h_list.append(h)
        if self.JK == "last":
            node_representation = h_list[-1]
        elif self.JK == "sum":
            h_list = [h.unsqueeze(0) for h in h_list]
            node_representation = torch.sum(torch.cat(h_list[1:], dim=0), dim=0)
        return node_representation

class GNN_graphpred(torch.nn.Module):
    def __init__(self, num_layer, emb_dim, num_tasks, JK="last", drop_ratio=0, graph_pooling="mean", gnn_type="gin",
                 final_linear=True, layer_number=1):
        super(GNN_graphpred, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio
        self.JK = JK
        self.emb_dim = emb_dim
        self.num_tasks = num_tasks
        self.final_linear = final_linear
        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")
        self.gnn = GNN(num_layer, emb_dim, JK, drop_ratio, gnn_type=gnn_type)
        if graph_pooling == "sum":
            self.pool = global_add_pool
        elif graph_pooling == "mean":
            self.pool = global_mean_pool
        elif graph_pooling == "max":
            self.pool = global_max_pool
        elif graph_pooling == "attention":
            self.pool = GlobalAttention(gate_nn=torch.nn.Linear(emb_dim, 1))
        else:
            raise ValueError("Invalid graph pooling type.")
        if final_linear:
            self.graph_pred_linear = torch.nn.ModuleList()
            for i in range(layer_number - 1):
                self.graph_pred_linear.append(torch.nn.Linear(2 * self.emb_dim, 2 * self.emb_dim))
                self.graph_pred_linear[-1].reset_parameters()
                self.graph_pred_linear.append(torch.nn.ReLU())
            self.graph_pred_linear.append(torch.nn.Linear(2 * self.emb_dim, self.num_tasks))
            self.graph_pred_linear[-1].reset_parameters()
    def from_pretrained(self, model_file):
        self.gnn.load_state_dict(torch.load(model_file, map_location='cpu'))
    def forward(self, data, prompt=None):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        node_representation = self.gnn(x, edge_index, edge_attr, prompt, batch)
        pooled = self.pool(node_representation, batch)
        center_node_rep = node_representation[data.center_node_idx]
        graph_rep = torch.cat([pooled, center_node_rep], dim=1)
        emb = graph_rep
        if self.final_linear:
            for i in range(len(self.graph_pred_linear)):
                emb = self.graph_pred_linear[i](emb)
        return emb

if __name__ == "__main__":
    pass