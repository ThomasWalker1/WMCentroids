ENV=tworooms          # pusht | cube | tworooms | reacher
STABLEWM_HOME="${STABLEWM_HOME:-${HOME}/.stable-wm}"

./run_exp1.sh $ENV 0 1 2           # alignment, episodes 0–2
./run_exp5.sh $ENV 0 1 2 3 4       # expert vs. shuffled, 5 episodes
./run_exp6.sh $ENV 0               # pixel saliency, episode 0
