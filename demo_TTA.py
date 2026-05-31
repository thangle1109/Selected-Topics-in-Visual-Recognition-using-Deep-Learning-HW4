import argparse
import subprocess
from tqdm import tqdm
import numpy as np

import torch
from torch.utils.data import DataLoader
from net.model import PromptIR, AuxClsPromptIR

from utils.dataset_utils import TestSpecificDataset
import lightning.pytorch as pl
import torch.nn.functional as F
import torch.nn as nn 
import os
import zipfile

def pad_input(input_,img_multiple_of=8):
        height,width = input_.shape[2], input_.shape[3]
        H,W = ((height+img_multiple_of)//img_multiple_of)*img_multiple_of, ((width+img_multiple_of)//img_multiple_of)*img_multiple_of
        padh = H-height if height%img_multiple_of!=0 else 0
        padw = W-width if width%img_multiple_of!=0 else 0
        input_ = F.pad(input_, (0,padw,0,padh), 'reflect')

        return input_,height,width

def tile_eval(model,input_,tile=128,tile_overlap =32):
    b, c, h, w = input_.shape
    tile = min(tile, h, w)
    assert tile % 8 == 0, "tile size should be multiple of 8"

    stride = tile - tile_overlap
    h_idx_list = list(range(0, h-tile, stride)) + [h-tile]
    w_idx_list = list(range(0, w-tile, stride)) + [w-tile]
    E = torch.zeros(b, c, h, w).type_as(input_)
    W = torch.zeros_like(E)

    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            in_patch = input_[..., h_idx:h_idx+tile, w_idx:w_idx+tile]
            out_patch = model(in_patch)
            out_patch_mask = torch.ones_like(out_patch)

            E[..., h_idx:(h_idx+tile), w_idx:(w_idx+tile)].add_(out_patch)
            W[..., h_idx:(h_idx+tile), w_idx:(w_idx+tile)].add_(out_patch_mask)
    restored = E.div_(W)

    restored = torch.clamp(restored, 0, 1)
    return restored


def get_gaussian_weight(tile, device, dtype, sigma_scale=0.125):
    """
    Create 2D Gaussian weight map with high weight at center
    and low weight near patch borders.
    Shape: [1, 1, tile, tile]
    """
    coords = torch.arange(tile, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")

    center = (tile - 1) / 2.0
    sigma = tile * sigma_scale

    weight = torch.exp(-((xx - center) ** 2 + (yy - center) ** 2) / (2 * sigma ** 2))
    weight = weight / weight.max()

    return weight[None, None, :, :]

def gaussian_tile_eval(model, input_, tile=128, tile_overlap=32):
    b, c, h, w = input_.shape
    tile = min(tile, h, w)

    assert tile % 8 == 0, "tile size should be multiple of 8"
    assert tile_overlap < tile, "tile_overlap must be smaller than tile"

    stride = tile - tile_overlap

    h_idx_list = list(range(0, h - tile, stride)) + [h - tile]
    w_idx_list = list(range(0, w - tile, stride)) + [w - tile]

    E = torch.zeros(b, c, h, w).type_as(input_)
    W = torch.zeros_like(E)

    gaussian_mask = get_gaussian_weight(
        tile=tile,
        device=input_.device,
        dtype=input_.dtype,
        sigma_scale=0.125,
    )

    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            in_patch = input_[..., h_idx:h_idx + tile, w_idx:w_idx + tile]
            out_patch = model(in_patch)

            out_patch_mask = gaussian_mask.expand_as(out_patch)

            E[..., h_idx:h_idx + tile, w_idx:w_idx + tile].add_(out_patch * out_patch_mask)
            W[..., h_idx:h_idx + tile, w_idx:w_idx + tile].add_(out_patch_mask)

    restored = E.div_(W.clamp_min(1e-8))
    restored = torch.clamp(restored, 0, 1)

    return restored


class PromptIRModel(pl.LightningModule):
    def __init__(self, use_aux_classifier):
        super().__init__()
        self.use_aux_classifier = use_aux_classifier
        if use_aux_classifier:
            self.net = AuxClsPromptIR(decoder=True)
        else:
            self.net = PromptIR(decoder=True)
        self.loss_fn  = nn.L1Loss()
    
    def forward(self,x):
        if self.use_aux_classifier:
            return self.net(x, return_logits=False)
        else:
            return self.net(x)
    
    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        ([clean_name, de_id], degrad_patch, clean_patch) = batch
        restored = self.net(degrad_patch)

        loss = self.loss_fn(restored,clean_patch)
        # Logging to TensorBoard (if installed) by default
        self.log("train_loss", loss)
        return loss
    
    def lr_scheduler_step(self,scheduler,metric):
        scheduler.step(self.current_epoch)
        lr = scheduler.get_lr()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Input Parameters
    parser.add_argument('--cuda', type=int, default=0)
    parser.add_argument('--mode',
                        type=int, default=3, help='0 for denoise, 1 for derain, 2 for dehaze, 3 for all-in-one')
    parser.add_argument('--test_path',
                        type=str, default="./dataset/test/degraded",
                        help='save path of test images, can be directory or an image')
    parser.add_argument('--output_path',
                        type=str, default="results/exp1/", help='output save path')
    parser.add_argument('--ckpt_path',
                        type=str, default="./checkpoints/exp1/exp1.ckpt", help='checkpoint save path')
    parser.add_argument('--tile',
                        type=bool,default=False,help="Set it to use tiling")
    parser.add_argument('--tile_size',
                        type=int, default=128, help='Tile size (e.g 720). None means testing on the original resolution image')
    parser.add_argument('--tile_overlap',
                        type=int, default=32, help='Overlapping of different tiles')
    parser.add_argument('--exp_name',
                        type=str, default="exp1", help='name of experiment')
    parser.add_argument('--use_aux_classifier',
                        action='store_true', help='Use AuxClsPromptIR instead of PromptIR')
    opt = parser.parse_args()


    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # construct the output dir
    os.makedirs(opt.output_path, exist_ok=True)

    np.random.seed(0)
    torch.manual_seed(0)

    # Make network
    if torch.cuda.is_available():
        torch.cuda.set_device(opt.cuda)
    print(f"Loading model {opt.ckpt_path}")
    net = PromptIRModel.load_from_checkpoint(opt.ckpt_path, use_aux_classifier=opt.use_aux_classifier, strict=False).to(device)
    net.eval()

    test_set = TestSpecificDataset(opt)
    testloader = DataLoader(test_set, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)

    print('Start testing...')
    images_dict = {}
    with torch.no_grad():
        # Define TTA transforms: (name, forward_transform, inverse_transform)
        tta_transforms = [
            ('orig', lambda x: x, lambda x: x),
            # ('rot90', lambda x: torch.rot90(x, 1, dims=(2, 3)), lambda x: torch.rot90(x, 3, dims=(2, 3))),
            ('rot180', lambda x: torch.rot90(x, 2, dims=(2, 3)), lambda x: torch.rot90(x, 2, dims=(2, 3))),
            # ('rot270', lambda x: torch.rot90(x, 3, dims=(2, 3)), lambda x: torch.rot90(x, 1, dims=(2, 3))),
            ('flip_v', lambda x: torch.flip(x, dims=(2,)), lambda x: torch.flip(x, dims=(2,))),
            ('flip_h', lambda x: torch.flip(x, dims=(3,)), lambda x: torch.flip(x, dims=(3,))),
        ]

        for ([clean_name], degrad_patch) in tqdm(testloader):
            degrad_patch = degrad_patch.to(device)

            # accumulate outputs from each augmentation
            acc = None
            for _name, fwd, inv in tta_transforms:
                inp = fwd(degrad_patch)
                if opt.tile is False:
                    out = net(inp)
                else:
                    inp_pad, h, w = pad_input(inp)
                    out = gaussian_tile_eval(net, inp_pad, tile=opt.tile_size, tile_overlap=opt.tile_overlap)
                    out = out[:, :, :h, :w]
                out = inv(out)
                acc = out if acc is None else acc + out

            restored = acc / float(len(tta_transforms))

            # Convert to numpy uint8 with shape (3, H, W)
            img_np = restored.detach().cpu().numpy()[0]
            img_np = (img_np * 255.0).round().clip(0, 255).astype(np.uint8)
            key = clean_name[0] + '.png'
            images_dict[key] = img_np

    # Save all restored images to pred.npz in output_path
    out_npz = os.path.join(opt.output_path, 'pred.npz')
    np.savez_compressed(out_npz, **images_dict)
    print(f'Saved {len(images_dict)} images to {out_npz}')

    # Create a zip archive containing pred.npz named {exp_name}.zip in the same output folder
    zip_name = os.path.join(opt.output_path, f"{opt.exp_name}.zip")
    with zipfile.ZipFile(zip_name, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_npz, arcname=os.path.basename(out_npz))
    print(f'Zipped pred.npz to {zip_name}')