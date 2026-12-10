import torch
import torch.nn as nn

from ..patchify import FEAT_DIM
from ..registry import SHARED_MODEL, model_by_name
from ..retinamil_2d import RetinaMIL2D
from ..retinamil_3d import RetinaMIL3D
from .fusion_layers import AMD_CLASSES, INDEPENDENT_SIGNS, amd_logits, head, projector, to_scores, trunk

MODALITIES = ("cfp", "oct")

# hardcoded dimensions that we used used during training
TRUNK_DIM = {"cfp": 768, "oct": 512}
PROJECTOR_DIM = {"cfp": 384, "oct": 256}
COMMON_DIM = 128
UNIQUE_DIM = 128 
CONCAT_HIDDEN_DIM = 512
SINGLE_HIDDEN_DIM = 256

AMD_BRANCH = {"cfp": "cfp_amd", "oct": "oct_amd"}

MAIN_HEAD_SIGNS = INDEPENDENT_SIGNS + ["STADE_ATRO", "STADE_NEO"]
UNIQUE_HEAD_SIGNS = {
    "cfp": ["DSINT", "DSD", "DSIND", "DRET", "SURFD", "STADE_ATRO", "STADE_NEO", "HYPER", "HYPO"],
    "oct": ["DCLA", "DPOIN", "STADE_ATRO", "STADE_NEO"],
}

class SharedRetinaMILNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.branches = nn.ModuleDict()

        for name in SHARED_MODEL["branches"]["cfp"]:
            n_classes = len(model_by_name(name)["labels"])
            self.branches[name] = RetinaMIL2D(n_classes, **SHARED_MODEL["zoom"]["cfp"])

        for name in SHARED_MODEL["branches"]["oct"]:
            n_classes = len(model_by_name(name)["labels"])
            self.branches[name] = RetinaMIL3D(n_classes, **SHARED_MODEL["zoom"]["oct"])



        self.trunks = nn.ModuleDict()
        self.single_heads = nn.ModuleDict()
        self.projectors = nn.ModuleDict()
        self.projector_skips = nn.ModuleDict()
        self.unique_heads = nn.ModuleDict()

        for modality in MODALITIES:
            n_branches = len(SHARED_MODEL["branches"][modality])
            dim = TRUNK_DIM[modality]

            self.trunks[modality] = trunk(n_branches * FEAT_DIM, dim)

            self.single_heads[modality] = head(dim, 
                                               SINGLE_HIDDEN_DIM, 
                                               len(MAIN_HEAD_SIGNS))
            self.projectors[modality] = projector(dim, 
                                                  PROJECTOR_DIM[modality], 
                                                  COMMON_DIM + UNIQUE_DIM)

            self.projector_skips[modality] = nn.Linear(dim, 
                                                       COMMON_DIM + UNIQUE_DIM, 
                                                       bias=False)
            self.unique_heads[modality] = nn.Linear(UNIQUE_DIM, 
                                                    len(UNIQUE_HEAD_SIGNS[modality]))

        concat_dim = TRUNK_DIM["cfp"] + TRUNK_DIM["oct"]
        self.concat_head = head(concat_dim, CONCAT_HIDDEN_DIM, len(MAIN_HEAD_SIGNS))
        self.shared_head = nn.Linear(COMMON_DIM, len(INDEPENDENT_SIGNS))
        self.shared_amd_head = nn.Linear(COMMON_DIM, len(AMD_CLASSES))

    def forward(self, 
                images, 
                return_branches=False):
        """images: {"cfp": (B, 3, 1536, 1536) and/or "oct": (B, 18, 512, 512)} and outputs logits (B, 11)"""

        h, amd, common, unique, branches = {}, {}, {}, {}, {}
        for modality, x in images.items():
            h[modality], amd[modality], outputs = self.encode(modality, x)
            branches.update(outputs)
            common[modality], unique[modality] = self.project(modality, h[modality])

        scores = self.main_scores(h)
        scores = scores + self.amd_branch_scores(amd)
        scores = scores + self.shared_scores(common)
        for modality in unique:
            unique_outputs = self.unique_heads[modality](unique[modality])
            scores = scores + to_scores(unique_outputs, UNIQUE_HEAD_SIGNS[modality])
        logits = self.scores_to_logits(scores)

        if return_branches:
            return logits, branches
        return logits

    ###############################
    ### For each modality

    def encode(self, modality, x):
        vectors = []
        outputs = {}
        for name in SHARED_MODEL["branches"][modality]:
            logits, embedding, attention = self.branches[name](x, return_embedding=True)
            vectors.append(embedding)
            outputs[name] = (logits, attention)
        h = self.trunks[modality](torch.cat(vectors, dim=-1))
        amd_branch_logits = outputs[AMD_BRANCH[modality]][0].float()
        return h.float(), amd_branch_logits, outputs

    def project(self, modality, h):
        z = self.projectors[modality](h) + self.projector_skips[modality](h)
        z = z.float()
        return z[:, :COMMON_DIM], z[:, COMMON_DIM:]

    ###############################
    ### Scores, summed over the heads

    def main_scores(self, h):
        if len(h) == 2:
            outputs = self.concat_head(torch.cat([h["cfp"], h["oct"]], dim=-1))
        else:
            modality = next(iter(h))
            outputs = self.single_heads[modality](h[modality])
        return to_scores(outputs, MAIN_HEAD_SIGNS)

    def amd_branch_scores(self, amd):
        average = sum(amd.values()) / len(amd)
        return to_scores(average, AMD_CLASSES)

    def shared_scores(self, common):
        if len(common) == 2:
            shared = 0.5 * (common["cfp"] + common["oct"])
        else:
            shared = next(iter(common.values()))
        scores = to_scores(self.shared_head(shared), INDEPENDENT_SIGNS)
        scores = scores + to_scores(self.shared_amd_head(shared), AMD_CLASSES)
        return scores

    @staticmethod
    def scores_to_logits(scores):
        logits = {}
        for i, sign in enumerate(INDEPENDENT_SIGNS):
            logits[sign] = scores[:, i]
        amd_scores = scores[:, len(INDEPENDENT_SIGNS):]
        logits["STADE_ATRO"], logits["STADE_NEO"] = amd_logits(amd_scores)
        return torch.stack([logits[label] for label in SHARED_MODEL["labels"]], dim=1)
