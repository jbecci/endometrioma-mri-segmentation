"""
MedSAM2 training model with everything frozen except the mask decoder.

box_margin_px widens each training box by that many pixels on each side.
"""

import logging

import torch
import training.model.sam2 as sam2_train
from sam2.modeling.sam2_utils import sample_box_points
from training.model.sam2 import SAM2Train

TRAINABLE = ("sam_mask_decoder.",)


def box_points_with_margin(margin):
    def sample(masks, **kwargs):
        coords, labels = sample_box_points(masks, **kwargs)
        h, w = masks.shape[-2:]
        coords = coords + torch.tensor([[-margin, -margin], [margin, margin]], device=coords.device)
        coords[..., 0].clamp_(0, w - 1)
        coords[..., 1].clamp_(0, h - 1)
        return coords, labels
    return sample


class SAM2TrainDecoderOnly(SAM2Train):
    def __init__(self, *args, box_margin_px=0, **kwargs):
        super().__init__(*args, **kwargs)
        n_train = n_all = 0
        for name, p in self.named_parameters():
            p.requires_grad = name.startswith(TRAINABLE)
            n_all += p.numel()
            n_train += p.numel() if p.requires_grad else 0
        logging.info(f"Decoder-only fine-tuning: {n_train:,} of {n_all:,} parameters trainable")

        if box_margin_px:
            sam2_train.sample_box_points = box_points_with_margin(box_margin_px)
            logging.info(f"Training boxes widened by {box_margin_px} px per side")

    def prepare_prompt_inputs(self, backbone_out, input, start_frame_idx=0):
        backbone_out = super().prepare_prompt_inputs(backbone_out, input, start_frame_idx)
        if self.num_correction_pt_per_frame == 0:
            backbone_out["frames_to_add_correction_pt"] = []
        return backbone_out
