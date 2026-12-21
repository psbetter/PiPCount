python ./evaluate_localization.py \
  --predictions /home/ps/PiPCount/exp/test_rec8k_pipcount/predictions.json \
  --annotations /home/ps/datasets/REC-8K/test_split_expanded_by_class.json \
  --radius-px 16 \
  --output /home/ps/PiPCount/exp/test_rec8k_pipcount/localization_metrics_r16_test.json
