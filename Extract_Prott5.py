import torch
import pandas as pd
import numpy as np
import re
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from transformers import T5Tokenizer, T5EncoderModel

# CONFIG
INPUT_FILE = "./input/id_cls_seq.csv"
OUTPUT_FILE = "embeddings_prott5.csv"
MODEL_ID = "Rostlab/prot_t5_xl_uniref50"
DEVICE = "cuda"

class ProteinDataset(Dataset):
    def __init__(self, csv_file):
        self.df = pd.read_csv(csv_file)
        self.df['UniProt_ID'] = self.df['UniProt_ID'].astype(str).str.strip()
        self.df['Sequence'] = self.df['Sequence'].astype(str).str.strip()
    def __len__(self): return len(self.df)
    def __getitem__(self, idx): return self.df.iloc[idx]['UniProt_ID'], self.df.iloc[idx]['Sequence']

def main():
    dataset = ProteinDataset(INPUT_FILE)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    tokenizer = T5Tokenizer.from_pretrained(MODEL_ID, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(MODEL_ID).to(DEVICE).eval()
    
    results = []
    with torch.no_grad():
        for uids, seqs in tqdm(loader, desc="ProtT5"):
            clean_seqs = [" ".join(list(re.sub(r"[UZOB]", "X", s))) for s in seqs]
            inputs = tokenizer(clean_seqs, add_special_tokens=True, padding=True, return_tensors="pt").to(DEVICE)
            
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                outputs = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'])
            
            emb = outputs.last_hidden_state
            for i, uid in enumerate(uids):
                mask = inputs['attention_mask'][i] == 1
                mean_emb = emb[i, mask].mean(dim=0).cpu().numpy()
                results.append([uid] + mean_emb.tolist())

    cols = ['UniProt_ID'] + [f'T5_{i}' for i in range(1024)]
    pd.DataFrame(results, columns=cols).to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(results)} ProtT5 embeddings.")

if __name__ == "__main__":
    main()
