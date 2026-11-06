# KenalKayu model card

## Model architecture

**Backbone**: EfficientNetB0 (pre-trained on ImageNet)  
**Head**: GlobalAveragePooling2D → Dropout(0.5) → Dense(10, softmax)  
**Input**: 224×224 RGB, EfficientNet preprocessing  
**Training**: Two-stage transfer learning
- Stage 1 (frozen backbone): 30 epochs, Adam 1e-3
- Stage 2 (fine-tuning top 40 layers): 20 epochs, Adam 5e-6

## Intended use

Research evaluation and prototype inference on images comparable to the collected CAIRO samples.
This model is not a general wood identifier.

## Recognised species

durian, gerutu, jelutong, keranji, keruing, machang, medang, perupok, sesendok, sinpoh.

## Training data summary

- train: 1101 images, 77 physical samples
- val: 379 images, 27 physical samples
- test: 262 images, 19 physical samples

## Split method

Images were split by physical `sample_code`, so all images from a physical sample remain in exactly one split.
Augmentation was applied only to the training split. The test split was reserved for final evaluation.

## Test metrics

Test metrics: TODO - run ml.evaluate.py for this experiment.

## Known limitations

- Results apply only to the 10 listed species and the collected data.
- Performance may not generalise to different cameras, preparation methods, lighting, or wood materials.
- Metadata, source approval, and data quality affect interpretation.
- Confidence thresholding does not make predictions reliable outside the collected domain.

**Warning:** this is not a general wood identifier.
