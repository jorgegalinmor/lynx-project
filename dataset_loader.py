from wildlife_datasets import datasets
from data.wildlife_dataset_coco import WildlifeDatasetCOCO
from open_set_split import open_set_split
import pandas as pd

# Paths are the folders where the archives were extracted by kagglehub / kaggle --unzip
czech_root = "/scratch/work/galindj1/kagglehub/datasets/picekl/czechlynx/versions/6/"
w10k_root  = "/scratch/work/galindj1/kagglehub/datasets/wildlifedatasets/wildlifereid-10k/versions/8/"
clef25_root = "/scratch/work/galindj1/kagglehub/competitions/animal-clef-2025/"
iberian_root = "/scratch/work/galindj1/lynx-project/data/iberianLynxCOCO-cropped/"
iberian_json_path = "/scratch/work/galindj1/lynx-project/data/iberianLynxCOCO/data/annotations/instances_all.json"

reid_columns = ['image_id', 'identity', 'path', 'date', 'orientation', 'species', 'split', 'dataset', 'open_state']

def load_czech_dataset():
    try:
        czech = datasets.CzechLynx(czech_root)
        print("CzechLynx loaded. Columns:", list(czech.df.columns))
    except Exception as e:
        print("CzechLynx raw load failed:", e)
    czech_metadata = pd.read_csv(czech_root + "/metadata.csv")
    czech_metadata
    
    czech_df = czech.df
    czech_df["split"] = czech_metadata["split-time_open"]
    czech_df["species"] = "lynx"
    czech_df["orientation"] = None
    czech_df = czech_df.drop(columns="original_split")
    czech_df["open_state"] = "known"
    czech_df.loc[(czech_df.split=="test") & (~czech_df.identity.isin(czech_df[czech_df.split=="train"].identity)),"open_state"] = "unknown"
    czech_df["path"] = czech_root + czech_df["path"]
    czech_df["dataset"] = "CzechLynx"
    return czech_df

def load_iberian_dataset():
    images_subdir = "images"  # relative to root
    iberian = WildlifeDatasetCOCO(root=iberian_root, json_path=iberian_json_path, images_subdir=images_subdir)
    print("n_samples:", len(iberian.df), "n_ids:", iberian.df['identity'].nunique())
    iberian_df = iberian.df
    iberian_df["species"] = "iberian_lynx"
    iberian_df["orientation"] = None
    iberian_df.loc[iberian.df.category.str.contains("izquierda"), "orientation"] = "left"
    iberian_df.loc[iberian.df.category.str.contains("derecha"), "orientation"] = "right"
    iberian_df["path"] = iberian_root + iberian_df["path"]
    iberian_df["dataset"] = "PropietaryIberian"
    iberian_df = iberian_df.rename(columns={"date_captured": "date"})
    iberian_split, report_iberian = open_set_split(iberian_df)
    return iberian_split

def load_w10k_dataset():
    try:
        w10k = datasets.WildlifeReID10k(w10k_root)
        print("WildlifeReID10k loaded. Columns:", list(w10k.df.columns))
    except Exception as e:
        print("WildlifeReID10k raw load failed:", e)
    
    w10k_df = w10k.df.drop(columns="cluster_id")
    w10k_df["open_state"] = "known"
    w10k_df.loc[(w10k_df.split=="test") & (~w10k_df.identity.isin(w10k_df[w10k_df.split=="train"].identity)),"open_state"] = "unknown"
    w10k_df["path"] = w10k_root + w10k_df["path"]
    return w10k_df

def load_clef25_dataset():
    try:
        clef25 = datasets.AnimalCLEF2025(clef25_root)
        print("AnimalClef2025 loaded. Columns:", list(clef25.df.columns))
    except Exception as e:
        print("AnimalClef2025 raw load failed:", e)

    clef25_df, report_clef = open_set_split(clef25.df[clef25.df["split"] == "database"].drop(columns="split"))
    clef25_df["path"] = clef25_root + clef25_df["path"]
    return clef25_df

def load_w10k_eurolynx_dataset():
    w10k_df = load_w10k_dataset()
    eurolynx_df = load_czech_dataset()
    w10k_euro_df = pd.concat([w10k_df[reid_columns], eurolynx_df[reid_columns]])
    return w10k_euro_df
    
def load_w10k_iberlynx_dataset():
    w10k_df = load_w10k_dataset()
    iberlynx_df = load_iberian_dataset()
    w10k_iberian_df = pd.concat([w10k_df[reid_columns], iberlynx_df[reid_columns]])
    return w10k_iberian_df

def load_w10k_lynx_dataset():
    w10k_df = load_w10k_dataset()
    iberlynx_df = load_iberian_dataset()
    eurolynx_df = load_czech_dataset()
    w10k_lynx_df = pd.concat([w10k_df[reid_columns], eurolynx_df[reid_columns], iberlynx_df[reid_columns]])
    return w10k_lynx_df

def load_clef25_iberian_dataset():
    clef25_df = load_clef25_dataset()
    iberlynx_df = load_iberian_dataset()
    clef25_iberian_df = pd.concat([clef25_df[reid_columns], iberlynx_df[reid_columns]])
    return clef25_iberian_df