import argparse
import numpy as np

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weight-decay', default=1e-4, type=float)
    parser.add_argument('--lr-drop', default=10, type=int)
    parser.add_argument('--clip-max-norm', default=0.1, type=float)
    parser.add_argument('--backbone', default='resnet50', type=str)
    parser.add_argument('--dilation', action='store_true')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--position-embedding', default='sine', type=str, choices=('sine', 'learned'))


    parser.add_argument('--repr-dim', default=512, type=int)
    parser.add_argument('--hidden-dim', default=256, type=int)
    parser.add_argument('--enc-layers', default=6, type=int)
    parser.add_argument('--dec-layers', default=6, type=int)
    parser.add_argument('--dim-feedforward', default=2048, type=int)
    parser.add_argument('--dropout', default=0.1, type=float)
    parser.add_argument('--nheads', default=8, type=int)
    parser.add_argument('--num-queries', default=100, type=int)
    parser.add_argument('--pre-norm', action='store_true')

    parser.add_argument('--no-aux-loss', dest='aux_loss', action='store_false')
    parser.add_argument('--set-cost-class', default=1, type=float)
    parser.add_argument('--set-cost-bbox', default=5, type=float)
    parser.add_argument('--set-cost-giou', default=2, type=float)
    parser.add_argument('--bbox-loss-coef', default=5, type=float)
    parser.add_argument('--giou-loss-coef', default=2, type=float)
    parser.add_argument('--eos-coef', default=0.1, type=float,
                        help="Relative classification weight of the no-object class")


    # training parameters
    parser.add_argument('--cache', action='store_true')
    parser.add_argument('--box-score-thresh', default=0.2, type=float)
    parser.add_argument('--fg-iou-thresh', default=0.5, type=float)
    parser.add_argument('--min-instances', default=3, type=int)
    parser.add_argument('--max-instances', default=15, type=int)

    # add CLIP model resenet
    # parser.add_argument('--clip_dir', default='./checkpoints/pretrained_clip/RN50.pt', type=str)
    # parser.add_argument('--clip_visual_layers', default=[3, 4, 6, 3], type=list)
    # parser.add_argument('--clip_visual_output_dim', default=1024, type=int)
    # parser.add_argument('--clip_visual_input_resolution', default=1344, type=int)
    # parser.add_argument('--clip_visual_width', default=64, type=int)
    # parser.add_argument('--clip_visual_patch_size', default=64, type=int)
    # parser.add_argument('--clip_text_output_dim', default=1024, type=int)
    # parser.add_argument('--clip_text_transformer_width', default=512, type=int)
    # parser.add_argument('--clip_text_transformer_heads', default=8, type=int)
    # parser.add_argument('--clip_text_transformer_layers', default=12, type=int)
    # parser.add_argument('--clip_text_context_length', default=13, type=int)

    #### add CLIP vision transformer

    ### ViT-L/14@336px START: emb_dim: 768
    # >>> vision_width: 1024,  vision_patch_size(conv's kernel-size&&stride-size): 14,
    # >>> vision_layers(#layers in vision-transformer): 24 ,  image_resolution:336;
    # >>> transformer_width:768, transformer_layers: 12, transformer_heads:12
    parser.add_argument('--clip_visual_layers_vit', default=24, type=list)
    parser.add_argument('--clip_visual_output_dim_vit', default=768, type=int)
    parser.add_argument('--clip_visual_input_resolution_vit', default=336, type=int)
    parser.add_argument('--clip_visual_width_vit', default=1024, type=int)
    parser.add_argument('--clip_visual_patch_size_vit', default=14, type=int)

    # parser.add_argument('--clip_text_output_dim_vit', default=512, type=int)
    parser.add_argument('--clip_text_transformer_width_vit', default=768, type=int)
    parser.add_argument('--clip_text_transformer_heads_vit', default=12, type=int)
    parser.add_argument('--clip_text_transformer_layers_vit', default=12, type=int)
    # ---END----ViT-L/14@336px----END----

    ### ViT-B-16 START
    # parser.add_argument('--clip_visual_layers_vit', default=12, type=list)
    # parser.add_argument('--clip_visual_output_dim_vit', default=512, type=int)
    # parser.add_argument('--clip_visual_input_resolution_vit', default=224, type=int)
    # parser.add_argument('--clip_visual_width_vit', default=768, type=int)
    # parser.add_argument('--clip_visual_patch_size_vit', default=16, type=int)

    # # parser.add_argument('--clip_text_output_dim_vit', default=512, type=int)
    # parser.add_argument('--clip_text_transformer_width_vit', default=512, type=int)
    # parser.add_argument('--clip_text_transformer_heads_vit', default=8, type=int)
    # parser.add_argument('--clip_text_transformer_layers_vit', default=12, type=int)
    # ---END----ViT-B-16-----END-----
    parser.add_argument('--clip_text_context_length_vit', default=77, type=int) # 13 -77

    parser.add_argument('--feat_mask_type', type=int, default=0,) # 0: dropout(random mask); 1: None

    parser.add_argument('--repeat_factor_sampling', default=False, type=lambda x: (str(x).lower() == 'true'),
                        help='apply repeat factor sampling to increase the rate at which tail categories are observed')

    parser.add_argument('--dataset_file', default='coco')

    ## **************** arguments for deformable detr **************** ##
    parser.add_argument('--d_detr', default=False, type=lambda x: (str(x).lower() == 'true'),)
    parser.add_argument('--lr_backbone', default=2e-5, type=float)
    # * Segmentation
    parser.add_argument('--masks', action='store_true',
                        help="Train segmentation head if the flag is provided")
    # Variants of Deformable `DETR`
    parser.add_argument('--with_box_refine', default=False, action='store_true')
    parser.add_argument('--two_stage', default=False, action='store_true')
    # Model parameters
    parser.add_argument('--frozen_weights', type=str, default=None,
                        help="Path to the pretrained model. If set, only the mask head will be trained")
    # * Backbone
    parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
                        help="Type of positional embedding to use on top of the image features")
    parser.add_argument('--position_embedding_scale', default=2 * np.pi, type=float,
                        help="position / size * scale")
    parser.add_argument('--num_feature_levels', default=4, type=int, help='number of feature levels')
    # * Transformer
    parser.add_argument('--dec_n_points', default=4, type=int)
    parser.add_argument('--enc_n_points', default=4, type=int)
    # * Loss coefficients
    parser.add_argument('--mask_loss_coef', default=1, type=float)
    parser.add_argument('--dice_loss_coef', default=1, type=float)
    parser.add_argument('--cls_loss_coef', default=2, type=float)
    parser.add_argument('--bbox_loss_coef', default=5, type=float)
    parser.add_argument('--giou_loss_coef', default=2, type=float)
    parser.add_argument('--focal_alpha', default=0.25, type=float)


    ## **************** arguments for deformable detr **************** ##


    parser.add_argument('--lr-head', default=1e-3, type=float)
    parser.add_argument('--lr-vit', default=1e-3, type=float)

    parser.add_argument('--zs', action='store_true') ## zero-shot
    parser.add_argument('--zs_type', type=str, default='rare_first', choices=['rare_first', 'non_rare_first', 'unseen_verb', 'uc0', 'uc1', 'uc2', 'uc3', 'uc4','unseen_object'])

    parser.add_argument('--dataset', default='hicodet', type=str)
    parser.add_argument('--partitions', nargs='+', default=['train2015', 'test2015'], type=str)
    parser.add_argument('--num_classes', type=int, default=117,)
    parser.add_argument('--data-root', default='./hicodet')


    parser.add_argument('--epochs', default=20, type=int)
    parser.add_argument('--batch-size', default=8, type=int)
    parser.add_argument('--num-workers', default=2, type=int)
    parser.add_argument('--eval', action='store_true')

    parser.add_argument('--clip_dir_vit', default='./checkpoints/pretrained_clip/ViT-B-16.pt', type=str)
    parser.add_argument('--pretrained', default='', help='Path to a pretrained detector')
    parser.add_argument('--resume', default='', help='Resume from a model')
    parser.add_argument('--output-dir', default='checkpoints')


    parser.add_argument('--use_hotoken', action='store_true')
    parser.add_argument('--use_prior', action='store_true')
    parser.add_argument('--use_exp', action='store_true')

    parser.add_argument('--alpha', default=0.5, type=float)
    parser.add_argument('--gamma', default=0.2, type=float)
    parser.add_argument('--hyper_lambda', type=float, default=2.8)

    # adapter
    parser.add_argument('--use_insadapter', action='store_true')
    parser.add_argument('--adapter_num_layers', type=int, default=1)
    parser.add_argument('--adapt_dim', default=32, type=int)
    parser.add_argument('--adapter_alpha', default=1., type=float)
    parser.add_argument('--adapter_pos', type=str, default='all', choices=['all', 'front', 'end', 'random', 'last', '03','47','811'])
    parser.add_argument('--adapter_scalar', default='learnable_scalar', type=str)

    ## prompt learning
    parser.add_argument('--use_prompt', action='store_true')
    parser.add_argument('--N_CTX', type=int, default=24)  # number of context vectors
    parser.add_argument('--CSC', action='store_true')  # class-specific context
    parser.add_argument('--CTX_INIT', type=str, default='')  # initialization words
    parser.add_argument('--CLASS_TOKEN_POSITION', type=str, default='end')  # # 'middle' or 'end' or 'front'

    ## Text-richness experiment (classname strings only; see utils/text_assets.py)
    #  T1 == original LAIN baseline (byte-identical trajectory).
    #  T2 == pose/contact/spatial appended into ONE sentence (single branch).
    #  T3 == 3 aspect prompts encoded in one batched pass, combined per class by a
    #        LEARNABLE gate (proportional per-branch weighting). T2 vs T3 isolates
    #        "merge all" vs "differentiate".
    parser.add_argument('--text_variant', type=str, default='T1',
                        choices=['T1', 'T2', 'T3'])
    parser.add_argument('--text_assets_dir', type=str, default='./data/text_assets')
    #  branch_combine (T3 only): mean = param-free average (default; trainable
    #  structure stays byte-identical to LAIN -> effect attributable to the text).
    #  gate = learnable combiner (adds params -> separate ablation, capacity confound).
    parser.add_argument('--branch_combine', type=str, default='mean',
                        choices=['mean', 'gate'])
    #  text_encode:
    #   step (default) = learnable CoOp ctx, text re-encoded every step (LAIN faithful).
    #   once           = NO learnable ctx; encode prompts ONCE with frozen CLIP,
    #                    cache the features, then only the gate learns on top.
    #                    -> T3 runs at ~T1 speed (no per-step 3x text encoding).
    parser.add_argument('--text_encode', type=str, default='step',
                        choices=['step', 'once'])

    ## branch5 — text<->image fusion (per-aspect logit ensemble at the matching step)
    #  Requires text_variant T3 (n_aspect=3). 'none' == branch4 (combine text once,
    #  one matmul). Otherwise per-aspect logits are combined per HO pair:
    #   mean  = logit-level ensemble of the 3 aspects (param-free).
    #   xgate = IMAGE-conditioned gate: weights over the 3 aspects come from the
    #           pair's visual feature (cross-branch communication; module 1).
    parser.add_argument('--fuse', type=str, default='none',
                        choices=['none', 'mean', 'xgate'])
    #  --geom (module 2): encode h/o/union-box geometry -> embedding, match it to
    #  the contact & spatial text aspects and add to the logits.
    parser.add_argument('--geom', action='store_true')
    #  --region (module 3): each aspect matches its OWN visual region pooled from
    #  the spatial feature map -- pose<->human box, contact<->intersection,
    #  spatial<->union box (param-free). Needs T3 (n_aspect=3) and --fuse mean/xgate.
    parser.add_argument('--region', action='store_true')

    # miscellaneous
    parser.add_argument('--job_id', default=1985, type=int)
    parser.add_argument('--vis', action='store_true')
    parser.add_argument('--debug', default=False, action='store_true')


    parser.add_argument('--seed', default=66, type=int)
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--port', default='7894', type=str)
    parser.add_argument('--print-interval', default=100, type=int)
    parser.add_argument('--world-size', default=1, type=int)

    return parser.parse_args()