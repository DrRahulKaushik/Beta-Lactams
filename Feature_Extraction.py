import os
import sys
import re
import itertools
import csv
import numpy as np
import pandas as pd
import networkx as nx
import subprocess
from Bio import SeqIO, PDB
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from PyBioMed.PyProtein import CTD, Autocorrelation
from scipy.spatial.distance import pdist, squareform

# --- CONFIGURATION ---
# Update this path to your actual stride binary location
STRIDE_EXE = os.path.expanduser("~/APPS/bin/stride")

# The specific 30 features requested
SELECTED_30 = [
    "R", "_SolventAccessibilityD3025", "AVL", "LDR", "GearyAuto_Steric20",
    "AS_Hydrophobicity", "SDN", "MoranAuto_Steric17", "GearyAuto_Hydrophobicity19",
    "Coil_Pct", "MoranAuto_FreeEnergy24", "TF", "VK", "MoranAuto_ResidueASA30",
    "MoranAuto_ResidueVol24", "N", "MoranAuto_Hydrophobicity9", "DK", "DNT",
    "MoranAuto_AvFlexibility11", "MoranAuto_Mutability10", "MoranAuto_Steric13",
    "_PolarityD1075", "_ChargeD3050", "T", "Avg_Path_Length", 
    "MoranAuto_ResidueASA28", "DT", "II", "_PolarizabilityD3025"
]

def get_sequence_features(fasta_path):
    record = next(SeqIO.parse(fasta_path, "fasta"))
    seq = re.sub(r'[^ACDEFGHIKLMNPQRSTVWY]', '', str(record.seq).upper())
    clean_id = "".join(filter(str.isalnum, str(record.id)))
    
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    feat = {"ID": clean_id}
    
    # AAC, DPC, TPC
    for aa in amino_acids: feat[aa] = seq.count(aa) / len(seq)
    for di in [''.join(i) for i in itertools.product(amino_acids, repeat=2)]:
        feat[di] = seq.count(di) / (len(seq) - 1)
    
    # Note: TPC (3-mers) is massive (8000+). We calculate only if needed or specific ones.
    # To keep performance for single-run, we extract only requested TPC if they exist in SELECTED_30
    tpc_req = [x for x in SELECTED_30 if len(x) == 3 and x.isupper()]
    for tri in tpc_req:
        feat[tri] = seq.count(tri) / (len(seq) - 2)

    # Physico-chemical
    pa = ProteinAnalysis(seq)
    feat["MW"], feat["pI"], feat["II"] = pa.molecular_weight(), pa.isoelectric_point(), pa.instability_index()
    
    # PyBioMed descriptors
    feat.update(CTD.CalculateCTD(seq))
    feat.update(Autocorrelation.CalculateAutoTotal(seq))
    
    return feat, seq

def get_structural_features(pdb_path):
    # STRIDE Analysis
    ss_counts = {"Helix": 0, "Sheet": 0, "Coil": 0}
    total_res, total_sasa = 0, 0.0
    
    try:
        res = subprocess.run([STRIDE_EXE, pdb_path], capture_output=True, text=True, check=True)
        for line in res.stdout.splitlines():
            if line.startswith("ASG"):
                ss_code = line[24]
                sasa = float(line[64:70].strip()) if line[64:70].strip() else 0.0
                total_sasa += sasa
                total_res += 1
                if ss_code in ["H", "G", "I"]: ss_counts["Helix"] += 1
                elif ss_code in ["E", "B", "b"]: ss_counts["Sheet"] += 1
                else: ss_counts["Coil"] += 1
    except: pass

    # Radius of Gyration
    parser = PDB.PDBParser(QUIET=True)
    struct = parser.get_structure('p', pdb_path)
    coords = np.array([a.get_coord() for a in struct.get_atoms() if a.get_name() == 'CA'])
    rg = np.sqrt(np.mean(np.sum((coords - np.mean(coords, axis=0))**2, axis=1))) if len(coords) > 0 else 0

    return {
        "Coil_Pct": round((ss_counts["Coil"] / total_res) * 100, 2) if total_res > 0 else 0,
        "Radius_of_Gyration": round(rg, 3)
    }

def get_graph_features(pdb_path):
    parser = PDB.PDBParser(QUIET=True)
    struct = parser.get_structure('p', pdb_path)
    coords = np.array([r['CA'].get_coord() for r in struct.get_residues() if 'CA' in r])
    
    if len(coords) < 2: return {"Avg_Path_Length": 0}
    
    adj = (squareform(pdist(coords)) < 8.0).astype(int)
    np.fill_diagonal(adj, 0)
    G = nx.from_numpy_array(adj)
    
    if nx.is_connected(G):
        path_len = nx.average_shortest_path_length(G)
    else:
        sub = G.subgraph(max(nx.connected_components(G), key=len))
        path_len = nx.average_shortest_path_length(sub)
        
    return {"Avg_Path_Length": round(path_len, 3)}

def parse_pocket_features(pdb_path):
    # This logic assumes the fpocket/ambler output exists in the same dir as pdb
    base = os.path.splitext(os.path.basename(pdb_path))[0]
    info_file = f"{base}_ambler_out/{base}_ambler_info.txt"
    
    # Default values
    feat = {"AS_Hydrophobicity": 0.0}
    if os.path.exists(info_file):
        # Simplified parser logic from Script 4
        with open(info_file, 'r') as f:
            for line in f:
                if "Hydrophobicity Score :" in line:
                    feat["AS_Hydrophobicity"] = float(line.split(":")[1].strip())
                    break
    return feat

def main():
    if len(sys.argv) < 3:
        print("Usage: python script.py <fasta> <pdb>")
        sys.exit(1)

    fasta_in, pdb_in = sys.argv[1], sys.argv[2]
    base_name = os.path.splitext(os.path.basename(fasta_in))[0]

    # 1. Extract all features
    full_features, _ = get_sequence_features(fasta_in)
    full_features.update(get_structural_features(pdb_in))
    full_features.update(get_graph_features(pdb_in))
    full_features.update(parse_pocket_features(pdb_in))

    # 2. Save Full Feature Set
    df_full = pd.DataFrame([full_features])
    df_full.to_csv(f"{base_name}_full.csv", index=False)

    # 3. Save Selected 30
    # Create a sub-dictionary with only requested keys (defaults to 0 if missing)
    selected_data = {"ID": full_features["ID"]}
    for f in SELECTED_30:
        selected_data[f] = full_features.get(f, 0)
    
    df_sel = pd.DataFrame([selected_data])
    df_sel.to_csv(f"{base_name}_Selected30.csv", index=False)

    print(f"Done! Created {base_name}_full.csv and {base_name}_Selected30.csv")

if __name__ == "__main__":
    main()
