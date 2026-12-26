""" Python 3.11.0

Выполните (для мака):
python3 -m pip install -r requirements.txt
python3 solution.py
"""

import math
import re
from collections import Counter
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

words = "again these they this before cons bro being rel rem time only a differ dec use their b and"
pieces = "hn ific ick urn ative ation ate in ne iz ial iel oc or art other ural olog ility al ia b l ent on ic rans ut it ull ult le lene ations ib"
tok = [" " + word for word in words.split()]+pieces.split()
tokenize = re.compile("|".join(map(re.escape,sorted(tok, key = len, reverse = True))) + r"|.")
token_ids = {token: idx for idx, token in enumerate(tok, start= 1)}

def cou_tok(texts):
    cou = [Counter(tokenize.findall(text)) for text in texts]
    return np.array([[row[token] for token in tok] for row in cou],dtype = np.float32)

def encode(texts):
    rows = [sorted(token_ids.get(token, 0) for token in tokenize.findall(text)) for text in texts]
    return torch.tensor([(row + [0] * 20)[: 20] for row in rows])


def input_feat(cou, variant):
    fract = cou /np.maximum(cou.sum(axis = 1, keepdims= True), 1)
    if variant == 0:
        return np.column_stack((cou,np.log1p(cou), fract, *(cou >= i for i in range(1, 5))))
    if variant == 1:
        return np.column_stack((np.sqrt(cou), fract,cou >= 1, cou >= 2))
    return np.column_stack((cou, np.sqrt(cou), fract))

def skl_score(tr_cou, labels, test_cou):
    groups = []
    for variant, alpha, width in [(0, 3, (128, 64)),(1, 2, (160, 80)), (2, 1, (160, 80))]:
        sc = StandardScaler()
        x = sc.fit_transform(input_feat(tr_cou, variant)).clip(-8,8)
        z = sc.transform(input_feat(test_cou, variant)).clip(-8,8)
        proba = []
        for seed in (42, 17, 81):
            model = MLPClassifier(
                hidden_layer_sizes = width,
                alpha= alpha,
                batch_size = 256,
                max_iter= 110,
                early_stopping= True,
                random_state= seed
            )
            model.fit(x, labels)
            scores = model.predict_proba(z)[:, 1]
            proba.append(scores)
        groups.append(np.mean(proba, axis = 0))
    return np.mean(groups, axis= 0)

def token_feat(texts):
    cou = cou_tok(texts)
    lengths = cou.sum(axis = 1, keepdims= True).clip(min = 1)
    pres = cou > 0
    return np.column_stack((
        np.sqrt(cou), cou, cou/ lengths, pres, lengths, pres.sum(axis= 1)
    ))

def fit_pred(tr, labels, test, *, width, seed):
    torch.manual_seed(seed)
    feat = tr.shape[1]
    model = nn.Sequential(
        nn.Linear(feat, width),
        nn.BatchNorm1d(width),
        nn.GELU(),
        nn.Dropout(0.10),
        nn.Linear(width, width //2),
        nn.BatchNorm1d(width // 2),
        nn.GELU(),
        nn.Dropout(0.10),
        nn.Linear(width// 2, 1)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr = 0.002, weight_decay= 0.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = 75, eta_min = 0.00012)
    criterion = nn.BCEWithLogitsLoss()
    predic = []
    for epoch in range(1, 21):
        model.train()
        order = torch.randperm(len(tr))
        batchs = order.tensor_split(max(1,len(tr) // 384))
        for ind in batchs:
            optimizer.zero_grad(set_to_none = True)
            logits = model(tr[ind] ).squeeze(1)
            criterion(logits, labels[ind]).backward()
            optimizer.step()
        schedule.step()
        if epoch >= 11:
            model.eval()
            with torch.inference_mode():
                predic.append(model(test).squeeze(1).sigmoid().numpy())
    return np.mean(predic, axis = 0)

class TokenModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(len(tok)+1, 48, padding_idx = 0)
        self.attention = nn.TransformerEncoderLayer(48, 4, 96,
                    activation = "gelu", batch_first =True, norm_first = True
        )
        self.classifier = nn.Sequential(
            nn.Linear(97, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(128, 1)
        )

    def forward(self, tok):
        padding = tok == 0
        values = self.attention(self.embed(tok), src_key_padding_mask = padding)
        lengths = (~padding).sum(dim = 1, keepdim = True).clamp(min = 1)

        mean = values.masked_fill(padding[:, :, None],0).sum(dim = 1) / lengths
        maximum = values.masked_fill(padding[:, :, None], -1000).amax(dim = 1)
        return self.classifier(torch.cat((mean, maximum, lengths / 15), dim = 1)).ravel()


def predict_comp(tr, test):
    labels = (tr["class"] == "outside").to_numpy()
    y = torch.tensor(labels, dtype= torch.float32)

    sc = StandardScaler()
    x = torch.tensor(sc.fit_transform(token_feat(tr.text)).clip(-7,7), dtype = torch.float32)
    z = torch.tensor(sc.transform(token_feat(test.text)).clip(-7, 7), dtype = torch.float32)

    neural = np.mean([fit_pred(x, y, z, width = width, seed = seed)
        for width, seed in ((192, 42),(256, 17), (192, 81))], axis = 0)
    with threadpool_limits(limits = 2), np.errstate(over= "ignore", invalid= "ignore", divide= "ignore"):
        sklearn = skl_score(cou_tok(tr.text), labels, cou_tok(test.text))

    previous = (0.75 * neural) + (0.25 * sklearn)

    torch.manual_seed(42)
    x, z = encode(tr.text), encode(test.text)
    model = TokenModel()
    optimizer= torch.optim.AdamW(model.parameters(), lr = 0.002, weight_decay = 0.03)
    loss = nn.BCEWithLogitsLoss()
    predi = []
    for epoch in range(1, 13):
        model.train()
        for ind in torch.randperm(len(x)).split(384):
            optimizer.zero_grad(set_to_none = True)
            loss(model(x[ind]), y[ind]).backward()
            optimizer.step()
        optimizer.param_groups[0]["lr"] = 0.00012 + 0.00188*(1 + math.cos(math.pi *epoch / 30)) / 2
        if epoch >= 9:
            model.eval()
            with torch.inference_mode():
                predi.append(torch.cat([model(batch).sigmoid() for batch in z.split(512)]).numpy())
    return previous, np.mean(predi, axis =0)

class FragmentModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(len(tok)+1, 48, padding_idx = 0)
        self.attention = nn.TransformerEncoderLayer(48, 4, 96,
                    activation = "gelu", batch_first = True, norm_first = True
        )
        size = 96 + len(tok) +1
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(size),
            nn.Linear(size, 192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192,96),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(96, 1)
        )

    def forward(self, tok):
        pres = tok != 0
        lengths = pres.sum(dim = 1, keepdim = True).clamp(min = 1)
        values = self.attention(self.embed(tok), src_key_padding_mask= ~pres)
        mean = (values * pres[:, :, None]).sum(dim = 1)/ lengths
        maximum = values.masked_fill(~pres[:, :, None], -1000).amax(dim = 1)

        cou = values.new_zeros((len(tok), self.embed.num_embeddings))
        cou.scatter_add_(1, tok, pres.to(values.dtype))
        feat = torch.cat((mean, maximum, cou[:, 1 :].sqrt(), lengths / 15), dim = 1)
        return self.classifier(feat).ravel()


def frag_scores(tr, test):
    torch.manual_seed(17)
    x, z = encode(tr.text), encode(test.text)
    y = torch.tensor((tr["class"] == "outside").to_numpy(), dtype = torch.float32)

    model = FragmentModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr = 0.002, weight_decay = 0.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 25, eta_min = 0.00012)
    loss =nn.BCEWithLogitsLoss()
    pred = []
    for epoch in range(1, 9):
        model.train()
        for ind in torch.randperm(len(x)).tensor_split(max(1, len(x) //384)):
            optimizer.zero_grad(set_to_none = True)
            loss(model(x[ind]), y[ind]).backward()
            optimizer.step()
        schedule.step()
        if epoch >= 6:
            model.eval()
            with torch.inference_mode():
                pred.append(torch.cat([model(batch).sigmoid() for batch in z.split(512)]).numpy())
    return np.mean(pred, axis = 0)

def masked_examples(tok):
    voc_size = len(token_ids)
    rows, pos = (tok != 0).nonzero(as_tuple = True)
    targets = tok[rows, pos]

    cou = torch.zeros(len(tok), voc_size+1)
    cou.scatter_add_(1, tok, (tok != 0).float())
    context = cou[rows]
    context[torch.arange(len(targets)), targets] -= 1
    return context[:, 1 :].sqrt(), targets-1, rows


def context_scores(tr, test):
    torch.manual_seed(190)
    x, targets, rows = masked_examples(encode(tr.text))
    z, hidden, test_rows = masked_examples(encode(test.text))

    test_tokens = encode(test.text)
    rep = (test_tokens[test_rows] == (hidden+1)[: , None]).sum(dim = 1)
    labels = torch.tensor((tr["class"]=="outside").to_numpy(), dtype = torch.float32)

    model = nn.Sequential(
        nn.Linear(len(tok)+1, 128),
        nn.BatchNorm1d(128),
        nn.GELU(),
        nn.Dropout(0.12),
        nn.Linear(128, 128),
        nn.BatchNorm1d(128),
        nn.GELU(),
        nn.Dropout(0.12),
        nn.Linear(128, len(tok))
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr = 0.002, weight_decay = 0.03)
    loss = nn.CrossEntropyLoss()
    scores = []
    for epoch in range(1, 13):
        model.train()
        for ind in torch.randperm(len(x)).tensor_split(max(1, len(x)//1024)):
            inputs = torch.column_stack((x[ind], labels[rows[ind]]))
            optimizer.zero_grad(set_to_none = True)
            loss(model(inputs),targets[ind]).backward()
            optimizer.step()

        if epoch in (8, 10, 12):
            model.eval()
            diff =[]
            with torch.inference_mode():
                for feat, ind in zip(z.split(4096), hidden.split(4096)):
                    ins = model(torch.column_stack((feat,torch.zeros(len(feat))))).log_softmax(1)
                    outs = model(torch.column_stack((feat, torch.ones(len(feat))))).log_softmax(1)
                    diff.append((outs - ins).gather(1, ind[: , None]).ravel())

                evid = torch.cat(diff) / rep
                tot = torch.zeros(len(test)).scatter_add_(0, test_rows, evid)
            scores.append(tot.numpy())
    return expit(0.5 * np.mean(scores, axis = 0))


def pretrained_scores(tr, test):
    torch.manual_seed(39)
    voc_size = len(token_ids)
    tr_tokens, test_tokens = encode(tr.text), encode(test.text)
    labels = torch.tensor((tr["class"]=="outside").to_numpy(), dtype = torch.float32)

    encoder = nn.Sequential(
        nn.Linear(voc_size,192),
        nn.BatchNorm1d(192),
        nn.GELU(),
        nn.Dropout(0.10),
        nn.Linear(192, 192),
        nn.BatchNorm1d(192),
        nn.GELU(),
        nn.Dropout(0.10)
    )
    model = nn.Sequential(encoder, nn.Linear(192, voc_size))
    optimizer = torch.optim.AdamW(model.parameters(), lr = 0.002, weight_decay = 0.03)
    masks, targets, zzz = masked_examples(tr_tokens)
    for i in range(10):
        for batch in torch.randperm(len(masks)).tensor_split(max(1,len(masks) // 1024)):
            optimizer.zero_grad(set_to_none = True)
            nn.functional.cross_entropy(model(masks[batch]), targets[batch]).backward()
            optimizer.step()

    cou = []
    for tok in (tr_tokens, test_tokens):
        row_cou = torch.zeros(len(tok), voc_size+1)
        row_cou.scatter_add_(1, tok, (tok != 0).float())
        cou.append(row_cou[:, 1 :].sqrt())
    x, z = cou
    head = nn.Sequential(
        nn.Linear(192,128),
        nn.BatchNorm1d(128),
        nn.GELU(),
        nn.Dropout(0.12),
        nn.Linear(128, 1)
    )
    model = nn.Sequential(encoder, *head)
    optimizer = torch.optim.AdamW([
        {"params": encoder.parameters(), "lr": 0.0007},
        {"params": head.parameters(), "lr": 0.002}], weight_decay = 0.03)
    pred = []
    for epoch in range(1, 13):
        model.train()
        for batch in torch.randperm(len(x)).tensor_split(max(1,len(x) //256)):
            optimizer.zero_grad(set_to_none = True)
            logits = model(x[batch]).ravel()
            nn.functional.binary_cross_entropy_with_logits(logits,labels[batch]).backward()
            optimizer.step()
        if epoch >= 8:
            model.eval()
            with torch.inference_mode():
                pred.append(model(z).ravel().sigmoid().numpy())
    return np.mean(pred, axis = 0)

torch.set_num_threads(2)
train = pd.read_csv("train.tsv", sep="\t")
test = pd.read_csv("test.tsv", sep="\t")

cou, attention = predict_comp(train, test)
frag = frag_scores(train, test)
cont = context_scores(train, test)
pretrained = pretrained_scores(train, test)

base = 0.8 * (0.52 * cou + 0.28 * attention + 0.20 * frag) + 0.2 * cont
scores = 0.7 * base + 0.3 * pretrained
classes = np.where(scores >= 0.49, "outside", "inside")
pd.DataFrame({"class": classes}).to_csv("submission.csv", index = False)