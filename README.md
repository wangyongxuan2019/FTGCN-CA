#  Table Tennis Action Recognition via Graph Convolutional Networks with Fuzzy Temporal Weighting and Channel Attention
### Data Processing

#### Directory Structure

Put downloaded data into the following directory structure:

```
- data/
  - tennis/
```

#### Generating Data

- Generate tennis dataset:

```

```

# Training & Testing

### Training

```
bash train.sh
```

Please check the configuration in the config directory.

### Testing

```
bash evaluate.sh
```

To ensemble the results of different modalities, run the following command:

```
bash ensemble.sh
```

## Acknowledgements

This repo is based on [2s-AGCN](https://github.com/lshiwjx/2s-AGCN) and [CTR-GCN](https://github.com/Uason-Chen/CTR-GCN). The data processing is borrowed from [SGN](https://github.com/microsoft/SGN) and [HCN](https://github.com/huguyuehuhu/HCN-pytorch), and the training strategy is based on [Hyperformer](https://github.com/ZhouYuxuanYX/Hyperformer).

Thanks to the original authors for their work!
