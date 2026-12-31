# 1-Shot Audio Classification under Background Shift
## Objectives:-
### To build a Audio Classification model using extracted MFCCs of sound files and examine how the model performs when the background changes

## Code Layout:-
- Folder 'spuraudio' contains the dataset, arranged in validation and test folders
- CSV files 'process_log' and 'process_log_test' which contain filenames, foregrounds and backgrounds arranged in tabular form
- 'preprocessing.py' contains the entire code for processing all audio-files, applying the medfilted-noise filter, and extracting (mean+std) MFCCs , delMFCCs into 80-D vectors which are saved in .npy files
- 'episodes.py' contains the code for running all the episodes, and calculating, accuracies of predicting changed and same background  queries
- 'episodes.csv', 'episodes_test.csv' contain logs of episodes for validation and test sets
- 'inspections.md' contains 3 different queries inspected manually

## Approach and Experiments:-

### Well, so I explored sound processing in detail before picking up the PS, learnt the basic variables involved, like sampling_rate, n_channels,hop_length, window_length and all that stuff, learnt about FFT,STFT,and MEL Spectrograms and MFCCs. Then I began the task extracting the audio-files into a CSV and their MFCCs in .npy so I dont have to worry about the audio files while I code.

### I experimented with different MFCCs counts, while learning I had seen that 13 is considered the best, but for this task, 20 has given the best results

### After experimenting with different variations (including del and double del MFCCs and using std along with mean) the final (mean+std) MFCCs , delMFCCs vector gave the best validation results

### Coming to episodes.py, I was a little confused on how to write the code for episodes, and to simulate the 3-shot 1-hot encoding. My code uses a nested dictionary to store the backgrounds for each foreground,so this is what my structure is. Then I sample three foregrounds randomly, same goes for backgrounds with a few eligibility tests. The resulting code is intuitive, but can be refactored. I did prefer to leave it this way, as its something easy to understand for me. 

# Experiment Results

| Split | Method | Matched Accuracy(%) | Changed Accuracy(%) | Gap(% pts) |
| --- | --- | --- | --- | --- |
| Validation | MFCC mean only+euc_dist | 67.8% | 48.9% | 18.9% |
| Validation | MFCC mean only+cos_sim | 71.1% | 43.3% | 27.8% |
| Validation | MFCC with delta(13+13) mean only+euc_dist | 67.8% | 50% | 17.8% |
| Validation | MFCC with delta(13+13) mean only+cos_sim | 70% | 43.3% | 26.7% |
| Validation | MFCC with delta(13+13) (mean,std)+euc_dist | 77.8% | 53.3% | 24.5% |
| Validation | MFCC with delta(80) (mean,std)+cos_sim | 77.8% | 53.3% | 24.5% |
| Validation |Added Medfilt filtering+euc_dist | 74.5% | 56.7% | 17.8% |
| Validation | Added Medfilt filtering+cos_sim | 74.5% | 56.7% | 17.8% |
| Test | Best Validation Model with euc_dist | 47.78% | 41.11% | 6.67% |
