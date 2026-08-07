                                                                            
import argparse
import json
import os
import zipfile
import numpy as np
import torch
import torch.nn as nn
from torch.nn import MSELoss
from torch.utils.data import DataLoader
from tqdm import tqdm
from pytorch_transformers import AdamW
from transformers import get_linear_schedule_with_warmup

import wandb

         
from networks.SentiLARE import RobertaForSequenceClassification
from utils.databuilder import set_up_data_loader
from utils.set_seed import set_random_seed
from utils.metric import score_model

DEVICE = torch.device("cuda:0")

                                  
                                                                        

                                              
def seed(x):
    try:
        return int(x)
    except Exception:
        return str(x)

def parser_args():
    parser = argparse.ArgumentParser()

            
    parser.add_argument("--dataset", type=str, choices=["mosi", "mosei"], default="mosi")
                                                                                          
    parser.add_argument("--data_path", type=str, default='./dataset/unaligned_504.pkl')
                                                                                             
    parser.add_argument("--max_seq_length", type=int, default=60)
    parser.add_argument("--train_batch_size", type=int, default=128)
    parser.add_argument("--dev_batch_size", type=int, default=128)
    parser.add_argument("--test_batch_size", type=int, default=128)
    parser.add_argument("--n_epochs", type=int, default=25)
    parser.add_argument("--beta_shift", type=float, default=1.0)
    parser.add_argument("--dropout_prob", type=float, default=0.2)
    parser.add_argument("--model", type=str,
                        choices=["bert-base-uncased", "xlnet-base-cased", "roberta-base"],
                        default="roberta-base")
                                                                                                         
    parser.add_argument("--model_name_or_path", default='./pretrained_model/sentilare_model/', type=str,
                        help="Path to pre-trained model or shortcut name")
                                                                            
    parser.add_argument("--learning_rate", type=float, default=6e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--gradient_accumulation_step", type=int, default=1)
    parser.add_argument("--test_step", type=int, default=50)
    parser.add_argument("--max_grad_norm", type=int, default=2)
    parser.add_argument("--warmup_proportion", type=float, default=0.06)
    parser.add_argument("--seed", type=seed, default=96, help="integer or 'random'")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float)

    parser.add_argument("--use_wandb", action="store_true", default=False)
    parser.add_argument("--head_xattn_layers", type=int, default=2,
                        help="跨模态注意力堆栈层数（Text↔Audio/Visual）")
    parser.add_argument("--head_xattn_heads", type=int, default=4,
                        help="跨模态/自注意力的多头数（需整除 hidden_size）")
    parser.add_argument("--head_ffn_mult", type=int, default=4,
                        help="交互块内 FFN 宽度倍率")
                   
    parser.add_argument("--head_use_ot", dest="head_use_ot", action="store_true",
                        help="启用 Sinkhorn OT 对齐")
    parser.add_argument("--no_head_use_ot", dest="head_use_ot", action="store_false",
                        help="禁用 Sinkhorn OT 对齐")
    parser.set_defaults(head_use_ot=True)
    parser.add_argument("--head_ot_eps", type=float, default=0.12,
                        help="Sinkhorn entropic 正则 ε")
    parser.add_argument("--head_ot_iters", type=int, default=8,
                        help="Sinkhorn 迭代次数")
    parser.add_argument("--head_ot_tau", type=float, default=2,
                        help="代价矩阵缩放系数（温度）")
    parser.add_argument("--head_msd", type=int, default=14,
                        help="multi-sample dropout 次数")

    parser.add_argument("--ERA_temp", type=float, default=4.0,
                        help="Fusion temperature for ERA weights; lower values make sample-wise differences more visible.")
    parser.add_argument("--ERA_entropy_w", type=float, default=0.01,
                        help="Light entropy regularization to avoid modal collapse while keeping adaptive variation.")
    return parser.parse_args()

                                                
def _detect_model_type(model_dir: str) -> str:
    cfg = os.path.join(model_dir, "config.json")
    if os.path.isfile(cfg):
        try:
            return json.load(open(cfg, encoding="utf-8")).get("model_type", "").lower()
        except Exception:
            pass
    return "bert" if os.path.isfile(os.path.join(model_dir, "vocab.txt")) else "roberta"

                                        
def _resolve_model_dir(p: str, fallback="./pretrained_model/sentilare_model"):
    """把各种奇怪输入修正为真正的模型目录:
       1) 如果传来的是 JSON 字符串，回退到 fallback
       2) 如果是 .zip，自动解压到同名目录
       3) 递归向下找到同时含 config.json 和 pytorch_model.bin 的那一层
    """
    s = str(p).strip()
                        
    if s.startswith("{") and s.endswith("}"):
        p = fallback

                
    if os.path.isfile(p) and p.endswith(".zip"):
        out = os.path.splitext(p)[0]
        os.makedirs(out, exist_ok=True)
        with zipfile.ZipFile(p) as zf:
            zf.extractall(out)
        p = out

                   
    if os.path.isdir(p):
        for root, _, files in os.walk(p):
            fs = set(files)
            if {"config.json", "pytorch_model.bin"} <= fs:
                return root

    raise FileNotFoundError(
        f"未在 {p} 找到包含 config.json 和 pytorch_model.bin 的目录；"
        f"如路径被覆盖成 JSON，请检查对 args.model_name_or_path 的赋值。"
    )

def prep_for_training(args, num_train_optimization_steps: int):
                      
    model_dir = _resolve_model_dir(args.model_name_or_path, fallback="./pretrained_model/sentilare_model")
    print(f"[Model] using directory = {model_dir}")

    mt = _detect_model_type(model_dir)
    print(f"[Model] detected model_type = {mt}")

    if mt in ("bert", "albert"):
        from networks.SentiLARE.modeling_sentilr import BertForSequenceClassification
        from pytorch_transformers import BertConfig           
        config = BertConfig.from_pretrained(model_dir, num_labels=1, finetuning_task='sst')

                                    
        config.head_xattn_layers = int(args.head_xattn_layers)
        config.head_xattn_heads  = int(args.head_xattn_heads)
        config.head_ffn_mult     = int(args.head_ffn_mult)
        config.head_use_ot       = bool(args.head_use_ot)
        config.head_ot_eps       = float(args.head_ot_eps)
        config.head_ot_iters     = int(args.head_ot_iters)
        config.head_ot_tau       = float(args.head_ot_tau)
        config.head_msd          = int(args.head_msd)
        config.ERA_temp          = float(args.ERA_temp)
        config.moddrop_p         = 0.05
        config.sp_align_w        = 0.0
        config.sp_orth_w         = 0.0
        config.sp_privsep_w      = 0.0
        config.sp_adv_w          = 0.0
        config.use_sp_adv        = False

        model = BertForSequenceClassification.from_pretrained(
            model_dir,
            config=config,
            pos_tag_embedding=True, senti_embedding=True, polarity_embedding=True
        )
        backbone = model.bert

    else:
        from networks.SentiLARE import RobertaForSequenceClassification
        from pytorch_transformers import RobertaConfig           
        config = RobertaConfig.from_pretrained(model_dir, num_labels=1, finetuning_task='sst')

                                    
        config.head_xattn_layers = int(args.head_xattn_layers)
        config.head_xattn_heads  = int(args.head_xattn_heads)
        config.head_ffn_mult     = int(args.head_ffn_mult)
        config.head_use_ot       = bool(args.head_use_ot)
        config.head_ot_eps       = float(args.head_ot_eps)
        config.head_ot_iters     = int(args.head_ot_iters)
        config.head_ot_tau       = float(args.head_ot_tau)
        config.head_msd          = int(args.head_msd)
        config.ERA_temp          = float(args.ERA_temp)
        config.moddrop_p         = 0.05
        config.sp_align_w        = 0.0
        config.sp_orth_w         = 0.0
        config.sp_privsep_w      = 0.0
        config.sp_adv_w          = 0.0
        config.use_sp_adv        = False

        model = RobertaForSequenceClassification.from_pretrained(
            model_dir,
            config=config,
            pos_tag_embedding=True, senti_embedding=True, polarity_embedding=True
        )
        backbone = model.roberta

    model.to(DEVICE)
                              
    param_optimizer = list(model.named_parameters())
    no_decay = ["bias", "LayerNorm.weight"]

    ce_module = getattr(backbone, "encoder").CE if hasattr(getattr(backbone, "encoder"), "CE") else None
    ce_params = list(ce_module.parameters()) if ce_module is not None else []
    ce_ids = {id(p) for p in ce_params}

    base_params_wd  = [p for n, p in param_optimizer if id(p) not in ce_ids and not any(nd in n for nd in no_decay)]
    base_params_nwd = [p for n, p in param_optimizer if id(p) not in ce_ids and     any(nd in n for nd in no_decay)]

    optimizer_grouped_parameters = [
        {"params": base_params_wd,  "weight_decay": args.weight_decay},
        {"params": ce_params,       "lr": args.learning_rate, "weight_decay": args.weight_decay},
        {"params": base_params_nwd, "weight_decay": 0.0},
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.warmup_proportion * num_train_optimization_steps),
        num_training_steps=int(num_train_optimization_steps),
    )
    return model, optimizer, scheduler

                                                          
def train_epoch(args, model: nn.Module, train_dataloader: DataLoader, optimizer, scheduler):
    model.train()
    preds, labels = [], []
    tr_loss, nb_tr_steps = 0.0, 0

    for step, batch in enumerate(tqdm(train_dataloader, desc="Iteration")):
        batch = tuple(t.to(DEVICE) for t in batch)
        input_ids, v_ids, a_ids, pos_ids, senti_ids, polarity_ids, visual, acoustic, input_mask, segment_ids, label_ids = batch
        visual = torch.squeeze(visual, 1)

        outputs = model(
            input_ids, visual, acoustic, v_ids, a_ids,
            pos_ids, senti_ids, polarity_ids,
            attention_mask=input_mask,
            token_type_ids=segment_ids,
        )
        logits = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        loss = MSELoss()(logits.view(-1), label_ids.view(-1))

        cls_head = model.module.classifier if hasattr(model, "module") else model.classifier
        era_w = getattr(cls_head, "last_ERA_weights", None)
        if era_w is not None and float(args.ERA_entropy_w) > 0.0:
            entropy = -(era_w * torch.log(era_w.clamp_min(1e-8))).sum(dim=1).mean()
            loss = loss - float(args.ERA_entropy_w) * entropy

        if args.gradient_accumulation_step > 1:
            loss = loss / args.gradient_accumulation_step

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        tr_loss += float(loss.item())
        nb_tr_steps += 1

        if (step + 1) % args.gradient_accumulation_step == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        preds.extend(np.squeeze(logits.detach().cpu().numpy()).tolist())
        labels.extend(np.squeeze(label_ids.detach().cpu().numpy()).tolist())

    return tr_loss / max(1, nb_tr_steps), np.array(preds), np.array(labels)


def evaluate_epoch(args, model: nn.Module, dataloader: DataLoader):
    model.eval()
    preds, labels = [], []
    total_loss, nb_steps = 0.0, 0

    with torch.no_grad():
        for step, batch in enumerate(dataloader):
            batch = tuple(t.to(DEVICE) for t in batch)
            input_ids, v_ids, a_ids, pos_ids, senti_ids, polarity_ids, visual, acoustic, input_mask, segment_ids, label_ids = batch
            visual = torch.squeeze(visual, 1)

            out = model(
                input_ids, visual, acoustic, v_ids, a_ids,
                pos_ids, senti_ids, polarity_ids,
                token_type_ids=segment_ids,
                attention_mask=input_mask,
                labels=None,
            )
            logits = out[0] if isinstance(out, (list, tuple)) else out
            loss = MSELoss()(logits.view(-1), label_ids.view(-1))
            if args.gradient_accumulation_step > 1:
                loss = loss / args.gradient_accumulation_step

            total_loss += float(loss.item()); nb_steps += 1

            b_pred = np.squeeze(logits.detach().cpu().numpy()).tolist()
            b_label = np.squeeze(label_ids.detach().cpu().numpy()).tolist()
            if not isinstance(b_pred, list):  b_pred  = [b_pred]
            if not isinstance(b_label, list): b_label = [b_label]
            preds.extend(b_pred)
            labels.extend(b_label)

    return total_loss / max(1, nb_steps), np.array(preds), np.array(labels)

def train(args, model, train_loader, test_loader, optimizer, scheduler, use_wandb: bool):
    for epoch_i in range(int(args.n_epochs)):
        train_loss, train_pre, train_label = train_epoch(args, model, train_loader, optimizer, scheduler)
        test_loss, test_pre, test_label = evaluate_epoch(args, model, test_loader)

        train_acc, train_mae, train_corr, train_f = score_model(train_pre, train_label)
        test_acc,  test_mae,  test_corr,  test_f  = score_model(test_pre,  test_label)
        non0_test_acc, _, _, non0_test_f = score_model(test_pre, test_label, use_zero=True)

        print(f"epoch:{epoch_i}, train_loss:{train_loss:.4f}, train_acc:{train_acc:.4f}, "
              f"test_loss:{test_loss:.4f}, test_acc:{test_acc:.4f}, test_corr:{test_corr:.4f}, "
              f"test_f1:{test_f:.4f}, test_mae:{test_mae:.4f}, non0_test_acc:{non0_test_acc:.4f}, non0_test_f1:{non0_test_f:.4f}")

        if use_wandb:
            wandb.log({
                "epoch": epoch_i,
                "train_loss": train_loss,
                "train_acc": train_acc, "train_corr": train_corr,
                "test_loss": test_loss, "test_acc": test_acc,
                "test_mae": test_mae, "test_corr": test_corr, "test_f_score": test_f,
                "non0_test_acc": non0_test_acc, "non0_test_f1": non0_test_f,
            })

    return None


def main():
    args = parser_args()
    set_random_seed(args.seed)
    if args.use_wandb:
        wandb.init(project="SCEF", reinit=True, config=vars(args))
    else:
        os.environ["WANDB_MODE"] = "disabled"

    train_loader, dev_loader, test_loader, num_train_optimization_steps = set_up_data_loader(args)
    model, optimizer, scheduler = prep_for_training(args, num_train_optimization_steps)
    train(args, model, train_loader, test_loader, optimizer, scheduler, use_wandb=args.use_wandb)

    if args.use_wandb:
        wandb.finish()

if __name__ == "__main__":
    main()


