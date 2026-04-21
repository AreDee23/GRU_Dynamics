# miniTHINGS starter

Template repository to get started with the miniTHINGS recordings collected at the NIN.

See [installation instructions](INSTALLATION.md) on how to get set up.
See [here](submit) for submission scripts to SLURM on the HPC.

Before any of the other scripts will run, you first need to run the dprime script: this creates the mask for 'good' channels that have signal. This is expected by all other scripts. Alternatively, you can set the dprime threshold parameter to -1 in any analysis script. This skips channel selection and includes all channels in the dataset.
