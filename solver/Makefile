# Single unified exact Punto solver (`psolve.cpp`)
# Builds:
#   psolve        : General (V, L, B, K, C) exact solver for all variants
#   psolve_s3r6   : Specialized 4x4 L=3 build for (6,3,4,2,1) (24 cards, ~11s on 16T)
#   psolve_s3r7   : Specialized 4x4 L=3 build for (7,3,4,2,1) (28 cards, ~25m on 10T)
#   psolve_s3r8   : Specialized 4x4 L=3 build for (8,3,4,2,1) (32 cards)
#   psolve_verify8: Full-key zero-pooling verifier for (8,3,4,2,1)

CXX      ?= g++
CXXFLAGS := -std=c++17 -O3 -march=native -pthread -I.
DEPS     := psolve.cpp proof_store.hpp opening_frontier.hpp interval_table.hpp \
            triple_bounds.hpp two_colour_forks.hpp window_dominance.hpp \
            opening_graph.hpp replay_boards.hpp

.PHONY: all small3 clean

all: psolve psolve_s3r6 psolve_s3r7 psolve_s3r8

psolve: $(DEPS)
	$(CXX) $(CXXFLAGS) psolve.cpp -o $@

psolve_s3r6: $(DEPS)
	$(CXX) $(CXXFLAGS) -DPS_SMALL3_RANKS=6 psolve.cpp -o $@

psolve_s3r7: $(DEPS)
	$(CXX) $(CXXFLAGS) -DPS_SMALL3_RANKS=7 psolve.cpp -o $@

psolve_s3r8: $(DEPS)
	$(CXX) $(CXXFLAGS) -DPS_SMALL3_RANKS=8 -DPS_COMPACT_EIGHT psolve.cpp -o $@

psolve_verify8: $(DEPS)
	$(CXX) $(CXXFLAGS) -DPS_SMALL3_RANKS=8 -DPS_VERIFY_PAIRS psolve.cpp -o $@

clean:
	rm -f psolve psolve_s3r6 psolve_s3r7 psolve_s3r8 psolve_verify8
