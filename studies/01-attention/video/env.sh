# Token lists for the GPT-2 commands, so the commands on screen stay short.
# Use it with:  source env.sh
export REPEAT="$(cat repeat.tokens)"                    # 50 random tokens, then the same 50 again
export SNAKE="$(cat prompt.tokens)"                     # honey tiger milk silver snake glass rice mango honey tiger milk silver
export SNAKE_RED="$(cat donor-value.tokens)"            # the same list with " red" where snake was (position 5)
export SNAKE_STONE="$(cat donor-key-erase.tokens)"      # " stone" at position 4
export SNAKE_SILVER="$(cat donor-key-redirect.tokens)"  # " silver" at position 6
