##!/bin/bash
conda activate torch_topological

## 2D卷积  Top1: 71.83% Top5: 86.2%
python main.py --config config/tennis/default.yaml --work-dir work_dir/tennis/resnet --device 0 --model model.CNN.ResNet.Model

## LSTM Top1: 79.26% Top5: 89.06%
python main.py --config config/tennis/default.yaml --work-dir work_dir/tennis/lstm --device 0 --model model.RNN.ResLSTM.Model

## aagcn Top1: 88.47% Top5: 99.95%
python main.py --config config/tennis/default.yaml --work-dir work_dir/tennis/aagcn --device 0 --model model.GCN.2s-AGCN.aagcn.Model

## agcn Top1: 89.02% Top5: 99.85%
python main.py --config config/tennis/default.yaml --work-dir work_dir/tennis/agcn --device 0 --model model.GCN.2s-AGCN.agcn.Model

## 3D卷积 Top1: 89.77% Top5: 98.61%
python main.py --config config/tennis/default.yaml --work-dir work_dir/tennis/i3d --device 0 --model model.CNN.I3D.Model

## ctrgcn Top1: 91.25%  Top5: 99.01%
python main.py --config config/tennis/default.yaml --work-dir work_dir/tennis/ctrgcn --device 0 --model model.GCN.CTR-GCN.ctrgcn.Model

## fuzzy Top1: 93.7% Top5: 99.45%
python main.py --config config/tennis/default.yaml --model-args use_channel_attention=False --work-dir work_dir/tennis/fuzzy --device 0 --model model.GCN.FTCA-GCN.fuzzy_senet.Model

## senet Top1: 94.5% Top5: 99.64%
python main.py --config config/tennis/default.yaml --model-args use_channel_attention=False --work-dir work_dir/tennis/fuzzy --device 0 --model model.GCN.FTCA-GCN.fuzzy_senet.Model

## fuzzy+senet Top1: 96.03% Top5: 99.80%
python main.py --config config/tennis/default.yaml --work-dir work_dir/tennis/fuzzy_senet --device 0 --model model.GCN.FTCA-GCN.fuzzy_senet.Model