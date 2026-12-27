"""Predict the ten formulations and check the two fold 5, member 3 models on CPU."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

TABLES = Path(__file__).resolve().parent
ROOT = TABLES.parents[2]
sys.path.insert(0, str(ROOT))

from config.datasets import SOLVENT_COLUMNS, SALT_COLUMNS, MAX_MOLECULES
from modules.dataset_processing import FeatureEngineering, CollateFn
from modules.helena_ce.helena_ce_model import HELENA_CE
from modules.helena_ce.helena_ce_parameters import ARCHITECTURE
from modules.moiety_features import build_moiety_edges, map_atom_to_moiety, get_adj_matrix, get_dist_matrix
from modules.tokenizer.tokenizer_helena import Tokenizer
from modules.tokenizer.tokenizer_moiety_dict import MOIETIES
from modules.tokenizer.figure3_moieties import MOIETIES as FIGURE3

DATA = ROOT / "data"
PARITY = ROOT / "figures/SI_Fig_NestedCV_Regression/data"
COMPONENTS = SOLVENT_COLUMNS + SALT_COLUMNS
INPUTS = ["Row_ID", *COMPONENTS, "Method", "Current"]
DEFAULT = DATA / "helena_ce_trained_weights.pth"
EXPERIMENTAL = DATA / "checkpoints/experimental.pth"


def load_checkpoint(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    print(f"{path.name}   fold {weights['outer_fold']}   member {weights['model_idx']}   seed {weights['seed']}")
    return weights


@torch.inference_mode()
def predict(rows, weights, patterns):
    tokenizer = Tokenizer(patterns)
    tokenizer.moiety_key_map = weights["moiety_key_map"].copy()
    tokenizer.key_moiety_map = weights["key_moiety_map"].copy()
    tokenizer.next_key = weights["vocab_size"]
    mapping = {}
    for value in rows[COMPONENTS].stack().unique():
        smiles = value.rsplit(":", 1)[0].strip()
        if smiles in mapping:
            continue
        atoms, edges, ids, *_ = tokenizer.get_moieties(smiles)
        edges = build_moiety_edges(edges, map_atom_to_moiety(atoms))
        nodes = list(range(len(atoms)))
        mapping[smiles] = dict(moiety_ids=ids, adj_matrix=get_adj_matrix(nodes, edges),
                               dist_matrix=get_dist_matrix(nodes, edges))
    if tokenizer.moiety_key_map != weights["moiety_key_map"]:
        raise ValueError("Input contains a moiety outside the checkpoint vocabulary")
    dataset = FeatureEngineering(rows[INPUTS].copy(), tokenizer, mapping, None, 0)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=CollateFn(MAX_MOLECULES))
    model = HELENA_CE(**ARCHITECTURE, input_vocab_size=weights["vocab_size"], max_num_molecules=MAX_MOLECULES)
    model.load_state_dict(weights["model_state_dict"])
    model.eval()
    return np.concatenate([model(batch)["ce"].numpy().ravel() for batch in loader]).astype(float)


def equimolar(rows):
    """Equal-volume inputs have x_i = C_i/n. Set equal moles using 1/sum(1/C_i)."""
    result = rows.copy()
    for i, row in rows.iterrows():
        solvents = row[SOLVENT_COLUMNS].dropna()
        if len(solvents) > 1:
            amounts = [float(s.rsplit(":", 1)[1]) for s in solvents]
            common = len(amounts) / sum(1 / x for x in amounts)
            for col, value in solvents.items():
                result.at[i, col] = f"{value.rsplit(':', 1)[0]}:{common}"
    return result


def experiments():
    rows = pd.read_csv(TABLES / "experimental_results.csv").set_index("Row_ID", drop=False, verify_integrity=True)
    np.testing.assert_array_equal(rows.index, range(1, 11))
    inputs = rows[INPUTS]
    comparison = pd.DataFrame({"measured": rows.CE})
    recipes = [("stored", inputs), ("equimolar", equimolar(inputs))]
    for name, path in [("experimental", EXPERIMENTAL), ("default", DEFAULT)]:
        weights = load_checkpoint(path)
        for recipe, batch in recipes:
            lce = predict(batch, weights, MOIETIES)
            ce = 100 * (1 - 10 ** (-lce))
            if name == "experimental" and recipe == "stored":
                for file in ["experimental_predictions.csv", "experimental_parity.csv"]:
                    table = pd.read_csv(TABLES / file).set_index("Row_ID", verify_integrity=True)
                    np.testing.assert_array_equal(table.index, rows.index)
                    np.testing.assert_array_equal(table.Electrolyte, rows.Electrolyte)
                    if file == "experimental_parity.csv":
                        np.testing.assert_array_equal(table.CE_Measured, rows.CE)
                        np.testing.assert_array_equal(table.LCE_Measured, rows.LCE)
                    np.testing.assert_allclose(lce, table.LCE_Predicted, atol=1e-6, rtol=0)
                    np.testing.assert_allclose(ce, table.CE_Predicted, atol=1e-5, rtol=0)
                print(f"Both saved prediction tables match {len(rows)}/10 rows")
            column = f"{name}_{recipe}"
            comparison[column] = ce
            comparison[column + "_error_pp"] = ce - rows.CE
            eight = comparison.loc[[1, 2, 3, 4, 5, 6, 9, 10]]
            mae = eight[column + "_error_pp"].abs().mean()
            hee = eight.loc[[9, 10], column]
            print(f"{name.capitalize()} weights, {recipe}   HEE1 {hee.at[9]:.5f}%   HEE2 {hee.at[10]:.5f}%")
            print(f"  MAE {mae:.5f} pp   CE > 99.5% {(eight[column] > 99.5).sum()}/8"
                  f"   HEEs > 99.7% {(hee > 99.7).sum()}/2")
    print(comparison.to_csv(float_format="%.8f"), end="")


def held_out():
    source = DATA / "LMB_HELENA_CE.csv"
    if not source.is_file():
        source = DATA / "HELENA-CE-26.csv"
    if not source.exists():
        print("Held-out checks skipped. Supply LMB_HELENA_CE.csv as data/HELENA-CE-26.csv.")
        return
    print(f"Held-out inputs   {source.relative_to(ROOT)}")
    rows = pd.read_csv(source).set_index("Row_ID", drop=False, verify_integrity=True)
    for model, patterns, table in [
        (DEFAULT, MOIETIES, "default_run_parity.csv"),
        (DATA / "checkpoints/figure3.pth", FIGURE3, "all_parity_data.csv"),
    ]:
        test = pd.read_csv(PARITY / table).query("outer_fold == 5 and model_idx == 3 and split == 'test'")
        if len(test) != 200 or test.row_id.nunique() != 200:
            raise ValueError(f"Unexpected test set in {table}")
        subset = rows.loc[test.row_id]
        np.testing.assert_allclose(subset.LCE, test.target, atol=1e-7, rtol=0)
        values = predict(subset[INPUTS], load_checkpoint(model), patterns)
        np.testing.assert_allclose(values, test.prediction, atol=0.000501, rtol=0,
                                   err_msg=f"Check the CE input version in {source.name} against the hosted dataset.")
        print(f"{model.name} matches 200/200 in {table}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    experiments()
    held_out()
