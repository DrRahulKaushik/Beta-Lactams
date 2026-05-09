import os
import glob
import torch
import pandas as pd
from tqdm import tqdm

from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, SamplingConfig

# Paths
INPUT_CSV = "./input/id_cls_seq.csv"
PDB_DIR = "./structures"
OUTPUT = "esm3_multimodal_embeddings.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def find_pdb(uid):
    files = glob.glob(f"{PDB_DIR}/{uid}.pdb")
    return files[0] if files else None

def main():
    print(f"Loading ESM3 on {DEVICE}...")
    model = ESM3.from_pretrained("esm3_sm_open_v1", device=DEVICE)
    
    # We only need the IDs from the CSV; we will pull the sequence from the PDB
    df = pd.read_csv(INPUT_CSV)
    ids = df["UniProt_ID"].unique().tolist()
    
    results = []

    for uid in tqdm(ids, desc="Generating Multimodal Fingerprints"):
        pdb_path = find_pdb(uid)
        if not pdb_path:
            continue

        try:
            # (i) Structure-to-Vector Mapping
            # This loads the sequence AND coordinates directly from the PDB.
            # This GUARANTEES they are the same length.
            protein = ESMProtein.from_pdb(pdb_path)
            
            # (ii) Fix: Ensure no metadata causes the 'replace' error
            # We explicitly nullify function track if empty to avoid SDK bugs
            protein.function_annotations = []
            
            # (iii) Feature Integration
            # model.encode handles the synergy between sequence and structure
            protein_tensor = model.encode(protein)

            with torch.no_grad():
                # forward_and_sample as described in Section 2.4.2
                output = model.forward_and_sample(
                    protein_tensor, 
                    SamplingConfig(return_per_residue_embeddings=True)
                )

            # (iv) Representation Pooling
            res_emb = output.per_residue_embedding 
            if res_emb is not None:
                # Mean pooling to derive the structural-functional fingerprint
                vec = res_emb.mean(dim=0).cpu().numpy()
                results.append([uid] + vec.tolist())

        except Exception as e:
            print(f"Failure: {uid} | {e}")

    # Save Results
    if results:
        dim = len(results[0]) - 1
        cols = ["UniProt_ID"] + [f"ESM3_MM_{i}" for i in range(dim)]
        pd.DataFrame(results, columns=cols).to_csv(OUTPUT, index=False)
        print(f"Successfully processed {len(results)} proteins.")

if __name__ == "__main__":
    main()
