### Prerequistes
First create a conda environment:
```bash
conda create -n SCGS python=3.9
conda activate SCGS
pip install torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.1 --index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt
cd thirdly/pandaset/python && pip install .
```

## Dataset Preparation
### Nuscenes
We have released the code to reproduce our results on the Nuscenes dataset. Please download the Nuscenes dataset from [here](https://www.nuscenes.org/). After, we need to use a script to convert the dataset into our format.
```
python data_convert/nus.py \
    --data_dir /dataset/nuscenes \
    --ids 2  \
    --save_dir ./nus_data
```

### Training
```
CUDA_VISIBLE_DEVICES=0 python nus_exsample.py default \
    --eval_steps 30000 \
    --save_steps 30000 \
    --ply_steps 30000 \
    --save_ply \
    --disable_viewer \
    --data_factor 2 \
    --render_traj_path ellipse \
    --sequence_id 002 \
    --data_dir /dataset/nus_pandaset \
    --result_dir /dataset/expriments_log/gsplat/nus_test_opt/002 \
    --max_steps 30000 \
    --test_every 2 \
    --result_lidar_dir /dataset/expriments_log/gsplat/nus_test_opt/002/lidar
```
