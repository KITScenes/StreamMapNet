# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------
import os.path as osp
import shutil
import tempfile
import time

import numpy as np
import pycocotools.mask as mask_util
import torch
import torch.distributed as dist
from mmengine.dist import broadcast_object_list, get_dist_info
from mmengine.fileio import dump, load
from mmengine.utils import ProgressBar, mkdir_or_exist


def custom_encode_mask_results(mask_results):
    """Encode bitmap mask to RLE code. Semantic Masks only
    Args:
        mask_results (list | tuple[list]): bitmap mask results.
            In mask scoring rcnn, mask_results is a tuple of (segm_results,
            segm_cls_score).
    Returns:
        list | tuple: RLE encoded mask.
    """
    cls_segms = mask_results
    num_classes = len(cls_segms)
    encoded_mask_results = []
    for i in range(len(cls_segms)):
        encoded_mask_results.append(
            mask_util.encode(
                np.array(
                    cls_segms[i][:, :, np.newaxis], order='F',
                        dtype='uint8'))[0])  # encoded with RLE
    return [encoded_mask_results]

def custom_multi_gpu_test(model, data_loader, tmpdir=None, gpu_collect=False):
    """Test model with one or more processes (one GPU or the CPU each).
    Each process runs its part of the dataset (whole scenes, in order: the streaming memory) and the results are
    collected on rank 0 through files in 'tmpdir' (``gpu_collect`` is accepted and does the same). The batches go
    through the model's data preprocessor (the scatter of mmcv 1.x), with or without a DDP wrapper.
    Args:
        model (nn.Module): Model to be tested, plain or wrapped in (MM)DistributedDataParallel.
        data_loader (nn.Dataloader): Pytorch data loader (DataContainer collate).
        tmpdir (str): Path of directory to save the temporary results from
            different processes.
        gpu_collect (bool): kept for the interface; the results are collected through files.
    Returns:
        list: The prediction results (rank 0; None on the other ranks).
    """
    model.eval()
    module = model.module if hasattr(model, 'module') else model
    bbox_results = []
    mask_results = []
    dataset = data_loader.dataset
    rank, world_size = get_dist_info()
    if rank == 0:
        prog_bar = ProgressBar(len(dataset))
    time.sleep(2)  # This line can prevent deadlock problem in some cases.
    have_mask = False
    for i, data in enumerate(data_loader):
        with torch.no_grad():
            data = module.data_preprocessor(data, training=False)
            result = model(return_loss=False, rescale=True, **data)
            # encode mask results
            if isinstance(result, dict):
                if 'bbox_results' in result.keys():
                    bbox_result = result['bbox_results']
                    batch_size = len(result['bbox_results'])
                    bbox_results.extend(bbox_result)
                if 'mask_results' in result.keys() and result['mask_results'] is not None:
                    mask_result = custom_encode_mask_results(result['mask_results'])
                    mask_results.extend(mask_result)
                    have_mask = True
            else:
                batch_size = len(result)
                bbox_results.extend(result)

        if rank == 0:

            for _ in range(batch_size * world_size):
                prog_bar.update()

    # collect results from all ranks
    bbox_results = collect_results_cpu(bbox_results, len(dataset), tmpdir)
    tmpdir = tmpdir+'_mask' if tmpdir is not None else None
    if have_mask:
        mask_results = collect_results_cpu(mask_results, len(dataset), tmpdir)
    else:
        mask_results = None

    if mask_results is None:
        return bbox_results
    return {'bbox_results': bbox_results, 'mask_results': mask_results}


def collect_results_cpu(result_part, size, tmpdir=None):
    rank, world_size = get_dist_info()
    if world_size == 1:  # a single process (tools/test.py without a launcher): nothing to gather
        return result_part[:size]
    # create a tmp dir if it is not specified
    if tmpdir is None:
        # rank 0 makes it and tells the others (mmcv 1.x sent the name as a CUDA tensor)
        tmpdir = [None]
        if rank == 0:
            mkdir_or_exist('.dist_test')
            tmpdir = [tempfile.mkdtemp(dir='.dist_test')]
        broadcast_object_list(tmpdir, 0)
        tmpdir = tmpdir[0]
    else:
        mkdir_or_exist(tmpdir)
    # dump the part result to the dir
    dump(result_part, osp.join(tmpdir, f'part_{rank}.pkl'))
    dist.barrier()
    # collect all parts
    if rank != 0:
        return None
    else:
        # load results of all parts from tmp dir
        part_list = []
        for i in range(world_size):
            part_file = osp.join(tmpdir, f'part_{i}.pkl')
            part_list.append(load(part_file))
        # sort the results
        ordered_results = []
        '''
        bacause we change the sample of the evaluation stage to make sure that each gpu will handle continuous sample,
        '''
        #for res in zip(*part_list):
        for res in part_list:
            ordered_results.extend(list(res))
        # the dataloader may pad some samples
        print(f'\ntruncate {size} samples from {len(ordered_results)}')
        ordered_results = ordered_results[:size]
        # remove tmp dir
        shutil.rmtree(tmpdir)
        return ordered_results


def collect_results_gpu(result_part, size):
    return collect_results_cpu(result_part, size)
