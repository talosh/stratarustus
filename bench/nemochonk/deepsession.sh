#!/usr/bin/env bash
# the agent's real use: a conversation 98K deep with room for 196,608 tokens, additions of a few thousand tokens and replies in turn: deepsession.sh SUFFIX "A=1,A=2" [ROUNDS]; AS=5000: as two RTX 5000s
cd /nvme/strata-nemochonk
STEPS=${STEPS:-512:128,2048:192,1024:192,2560:192,2048:192,4096:192,1024:192} FROM=${FROM:-98304} CTX=${CTX:-196608} exec bin/session.sh "$1" "${2:-X=1}" "${3:-1}"
