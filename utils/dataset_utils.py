import os
import random
import copy
from PIL import Image
import numpy as np

from torch.utils.data import Dataset
from torchvision.transforms import ToPILImage, Compose, RandomCrop, ToTensor
import torch
from functools import lru_cache

from utils.image_utils import strong_random_augmentation, random_augmentation, crop_img
from utils.degradation_utils import Degradation
    
class PromptTrainDataset(Dataset):
    def __init__(self, args):
        super(PromptTrainDataset, self).__init__()
        self.args = args
        self.rs_ids = []
        self.snow_ids = []
        self.hazy_ids = []
        self.D = Degradation(args)
        self.de_temp = 0
        self.de_type = self.args.de_type
        print(self.de_type)

        self.de_dict = {'derain': 0, 'desnow': 1}

        self._init_ids()
        self._merge_ids()

        self.crop_transform = Compose([
            ToPILImage(),
            RandomCrop(args.patch_size),
        ])

        self.toTensor = ToTensor()

    def _init_ids(self):
        if 'derain' in self.de_type:
            self._init_rs_ids()
        if 'desnow' in self.de_type:
            self._init_snow_ids()

        random.shuffle(self.de_type)

    def _init_rs_ids(self):
        temp_ids = []
        rs = self.args.data_file_dir + "../rain.txt"
        temp_ids+= [self.args.derain_dir + id_.strip() for id_ in open(rs)]
        self.rs_ids = [{"clean_id":x,"de_type":0} for x in temp_ids]
        self.rs_ids = self.rs_ids * self.args.num_aug

        self.rl_counter = 0
        self.num_rl = len(self.rs_ids)
        print("Total Rainy Ids : {}".format(self.num_rl))

    def _init_snow_ids(self):
        temp_ids = []
        snow = self.args.data_file_dir + "../snow.txt"
        temp_ids += [self.args.desnow_dir + id_.strip() for id_ in open(snow)]
        self.snow_ids = [{"clean_id":x,"de_type":1} for x in temp_ids]
        self.snow_ids = self.snow_ids * self.args.num_aug

        self.snow_counter = 0
        self.num_snow = len(self.snow_ids)
        print("Total Snow Ids : {}".format(self.num_snow))    

    def _crop_patch(self, img_1, img_2):
        H = img_1.shape[0]
        W = img_1.shape[1]
        ind_H = random.randint(0, H - self.args.patch_size)
        ind_W = random.randint(0, W - self.args.patch_size)

        patch_1 = img_1[ind_H:ind_H + self.args.patch_size, ind_W:ind_W + self.args.patch_size]
        patch_2 = img_2[ind_H:ind_H + self.args.patch_size, ind_W:ind_W + self.args.patch_size]

        return patch_1, patch_2

    def _get_gt_name(self, rainy_name):
        gt_name = rainy_name.replace("degraded", "clean").replace("-", "_clean-")
        return gt_name

    def _get_nonhazy_name(self, hazy_name):
        dir_name = hazy_name.split("synthetic")[0] + 'original/'
        name = hazy_name.split('/')[-1].split('_')[0]
        suffix = '.' + hazy_name.split('.')[-1]
        nonhazy_name = dir_name + name + suffix
        return nonhazy_name

    def _merge_ids(self):
        self.sample_ids = []
        if "derain" in self.de_type:
            self.sample_ids+= self.rs_ids
        if "desnow" in self.de_type:
            self.sample_ids+= self.snow_ids        
        print(len(self.sample_ids))

    def __getitem__(self, idx):
        sample = self.sample_ids[idx]
        de_id = sample["de_type"]

        if de_id == 0:
            # Rain Streak Removal
            degrad_img = crop_img(np.array(Image.open(sample["clean_id"]).convert('RGB')), base=16)
            clean_name = self._get_gt_name(sample["clean_id"])
            clean_img = crop_img(np.array(Image.open(clean_name).convert('RGB')), base=16)
        elif de_id == 1:
            # Snow Streak Removal
            degrad_img = crop_img(np.array(Image.open(sample["clean_id"]).convert('RGB')), base=16)
            clean_name = self._get_gt_name(sample["clean_id"])
            clean_img = crop_img(np.array(Image.open(clean_name).convert('RGB')), base=16)

        degrad_patch, clean_patch = random_augmentation(*self._crop_patch(degrad_img, clean_img))

        clean_patch = self.toTensor(clean_patch)
        degrad_patch = self.toTensor(degrad_patch)

        return [clean_name, de_id], degrad_patch, clean_patch

    def __len__(self):
        return len(self.sample_ids)


class TrainSpecificDataset(Dataset):
    def __init__(self, args):
        super(TrainSpecificDataset, self).__init__()
        self.args = args

        # determine train root: prefer args.train_path, then args.data_file_dir+'/train', else repo-relative dataset/train
        train_root = None
        if hasattr(args, 'train_path') and args.train_path:
            train_root = args.train_path
        elif hasattr(args, 'data_file_dir') and args.data_file_dir:
            train_root = os.path.join(os.path.abspath(args.data_file_dir), 'train')
        else:
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
            train_root = os.path.join(repo_root, 'dataset', 'train')

        clean_dir = os.path.join(train_root, 'clean')
        degrad_dir = os.path.join(train_root, 'degraded')

        if not os.path.isdir(clean_dir) or not os.path.isdir(degrad_dir):
            raise Exception(f'Expected directories not found: {clean_dir} and {degrad_dir}')

        # collect image files
        extensions = {'.jpg', '.JPG', '.png', '.PNG', '.jpeg', '.JPEG', '.bmp', '.BMP'}
        clean_files = [f for f in os.listdir(clean_dir) if os.path.splitext(f)[1] in extensions]
        degrad_files = [f for f in os.listdir(degrad_dir) if os.path.splitext(f)[1] in extensions]

        # build mapping by basename (without extension)
        def basename_noext(fname):
            return os.path.splitext(fname)[0]

        clean_map = {basename_noext(f): os.path.join(clean_dir, f) for f in clean_files}
        degrad_map = {basename_noext(f): os.path.join(degrad_dir, f) for f in degrad_files}

        # filenames follow patterns: degraded = {task}-{id}, clean = {task}_clean-{id}
        pairs = []
        for degrad_base, degrad_path in degrad_map.items():
            # construct expected clean basename by replacing first '-' with '_clean-'
            clean_base = degrad_base.replace('-', '_clean-', 1)
            if clean_base in clean_map:
                task = degrad_base.split('-', 1)[0]
                pairs.append({'clean': clean_map[clean_base], 'degraded': degrad_path, 'task': task})

        if len(pairs) == 0:
            raise Exception(f'No matching clean/degraded filename pairs found in {train_root}')

        self.pairs = pairs
        self.toTensor = ToTensor()
        self.patch_size = getattr(args, 'patch_size', 128)
        
    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]

        degrad = crop_img(np.array(Image.open(pair['degraded']).convert('RGB')), base=16)
        clean = crop_img(np.array(Image.open(pair['clean']).convert('RGB')), base=16)

        H, W = degrad.shape[0], degrad.shape[1]
        ps = self.patch_size
        if H < ps or W < ps:
            raise Exception(f'Image {pair["degraded"]} smaller than patch_size {ps}')

        ind_H = random.randint(0, H - ps)
        ind_W = random.randint(0, W - ps)

        degrad_patch = degrad[ind_H:ind_H + ps, ind_W:ind_W + ps]
        clean_patch = clean[ind_H:ind_H + ps, ind_W:ind_W + ps]

        if self.args.use_strong_aug:
            degrad_patch, clean_patch = strong_random_augmentation(degrad_patch, clean_patch)
        else:
            degrad_patch, clean_patch = random_augmentation(degrad_patch, clean_patch)

        degrad_patch = self.toTensor(degrad_patch)
        clean_patch = self.toTensor(clean_patch)

        # determine de_id heuristically from filename (0=derain,1=desnow)
        de_id = 1 if ('snow' in pair['degraded'].lower() or 'snow' in pair['clean'].lower()) else 0

        return [pair['clean'], de_id], degrad_patch, clean_patch


class ValSpecificDataset(Dataset):
    """Validation dataset similar to TrainSpecificDataset but deterministic:
    - No random augmentation
    - Use center-crop to `patch_size` when image is larger
    - Resize to `patch_size` when image is smaller
    """
    def __init__(self, args):
        super(ValSpecificDataset, self).__init__()
        self.args = args

        # determine val root: prefer args.val_path, then args.data_file_dir+'/val', else repo-relative dataset/val
        val_root = None
        if hasattr(args, 'val_path') and args.val_path:
            val_root = args.val_path
        elif hasattr(args, 'data_file_dir') and args.data_file_dir:
            val_root = os.path.join(os.path.abspath(args.data_file_dir), 'val')
        else:
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
            val_root = os.path.join(repo_root, 'dataset', 'val')

        clean_dir = os.path.join(val_root, 'clean')
        degrad_dir = os.path.join(val_root, 'degraded')

        if not os.path.isdir(clean_dir) or not os.path.isdir(degrad_dir):
            raise Exception(f'Expected directories not found: {clean_dir} and {degrad_dir}')

        # collect image files
        extensions = {'.jpg', '.JPG', '.png', '.PNG', '.jpeg', '.JPEG', '.bmp', '.BMP'}
        clean_files = [f for f in os.listdir(clean_dir) if os.path.splitext(f)[1] in extensions]
        degrad_files = [f for f in os.listdir(degrad_dir) if os.path.splitext(f)[1] in extensions]

        def basename_noext(fname):
            return os.path.splitext(fname)[0]

        clean_map = {basename_noext(f): os.path.join(clean_dir, f) for f in clean_files}
        degrad_map = {basename_noext(f): os.path.join(degrad_dir, f) for f in degrad_files}

        pairs = []
        for degrad_base, degrad_path in degrad_map.items():
            clean_base = degrad_base.replace('-', '_clean-', 1)
            if clean_base in clean_map:
                task = degrad_base.split('-', 1)[0]
                pairs.append({'clean': clean_map[clean_base], 'degraded': degrad_path, 'task': task})

        if len(pairs) == 0:
            raise Exception(f'No matching clean/degraded filename pairs found in {val_root}')

        self.pairs = pairs
        self.toTensor = ToTensor()
        self.patch_size = getattr(args, 'patch_size', 128)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]

        degrad = crop_img(np.array(Image.open(pair['degraded']).convert('RGB')), base=16)
        clean = crop_img(np.array(Image.open(pair['clean']).convert('RGB')), base=16)

        H, W = degrad.shape[0], degrad.shape[1]
        ps = self.patch_size

        if H >= ps and W >= ps:
            # deterministic center-crop
            ind_H = (H - ps) // 2
            ind_W = (W - ps) // 2
            degrad_patch = degrad[ind_H:ind_H + ps, ind_W:ind_W + ps]
            clean_patch = clean[ind_H:ind_H + ps, ind_W:ind_W + ps]
        else:
            # resize both images to patch_size (deterministic)
            d_img = Image.fromarray(degrad)
            c_img = Image.fromarray(clean)
            d_img = d_img.resize((ps, ps), Image.BICUBIC)
            c_img = c_img.resize((ps, ps), Image.BICUBIC)
            degrad_patch = np.array(d_img)
            clean_patch = np.array(c_img)

        # No random augmentation for validation
        degrad_patch = self.toTensor(degrad_patch)
        clean_patch = self.toTensor(clean_patch)

        de_id = 1 if ('snow' in pair['degraded'].lower() or 'snow' in pair['clean'].lower()) else 0

        return [pair['clean'], de_id], degrad_patch, clean_patch


class TestSpecificDataset(Dataset):
    def __init__(self, args):
        super(TestSpecificDataset, self).__init__()
        self.args = args
        self.degraded_ids = []
        self.toTensor = ToTensor()
        self._init_degraded_ids(getattr(args, 'test_path', None))

    def _init_degraded_ids(self, root):
        extensions = {'.jpg', '.JPG', '.png', '.PNG', '.jpeg', '.JPEG', '.bmp', '.BMP'}
        if root is None:
            raise Exception('Please provide args.test_path')
        if os.path.isdir(root):
            name_list = []
            for image_file in sorted(os.listdir(root)):
                if os.path.splitext(image_file)[1] in extensions:
                    name_list.append(image_file)
            if len(name_list) == 0:
                raise Exception('The input directory does not contain any image files')
            self.degraded_ids = [os.path.join(root, f) for f in name_list]
        else:
            # single file
            if os.path.splitext(root)[1] in extensions and os.path.isfile(root):
                self.degraded_ids = [root]
            else:
                raise Exception('Please pass a valid image file or a directory containing images')
        print(f"Total Images : {len(self.degraded_ids)}")
        self.num_img = len(self.degraded_ids)

    def __getitem__(self, idx):
        path = self.degraded_ids[idx]
        degraded_img = crop_img(np.array(Image.open(path).convert('RGB')), base=16)
        name = os.path.basename(path).rsplit('.', 1)[0]
        degraded_img = self.toTensor(degraded_img)
        return [name], degraded_img

    def __len__(self):
        return self.num_img
    

