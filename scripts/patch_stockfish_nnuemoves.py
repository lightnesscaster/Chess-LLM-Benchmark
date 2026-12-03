"""Add an `nnuemoves` UCI command to a Stockfish 19 source tree (usage: SRC_DIR).

For every legal move in the current position it plays the move and prints the
static evaluation of the resulting position from the MOVER's perspective:
  final = Eval::evaluate() with optimism 0 (the static eval search uses)
  raw   = psqt + positional straight from the network
Positions in check are evaluated too (the stock `eval` command refuses them).
Nothing else in the engine changes; search is untouched. Used by the
stockfish-nnue-* players (engines/nnue_engine.py); scripts/build_nnue_stockfish.sh
runs it.
"""
import os
import sys

src = sys.argv[1]
def edit(name, old, new):
    p = os.path.join(src, name)
    s = open(p).read()
    assert old in s, (name, old[:40])
    s = s.replace(old, new, 1)
    open(p, 'w').write(s)

edit('evaluate.h',
     'std::string trace(Position& pos, const Eval::NNUE::Network& network);',
     'std::string trace(Position& pos, const Eval::NNUE::Network& network);\n'
     'std::string move_evals(Position& pos, const Eval::NNUE::Network& network);')

edit('evaluate.cpp', '#include "misc.h"', '#include "misc.h"\n#include "movegen.h"')

p = os.path.join(src, 'evaluate.cpp')
s = open(p).read()
i = s.rstrip().rfind('}  // namespace Stockfish')
s = s[:i] + r'''// Added for the no-search NNUE experiment (see patch_stockfish.py).
std::string Eval::move_evals(Position& pos, const Eval::NNUE::Network& network) {
    auto              caches = std::make_unique<Eval::NNUE::AccumulatorCaches>(network);
    std::stringstream ss;
    for (const auto& m : MoveList<LEGAL>(pos))
    {
        StateInfo st;
        pos.do_move(m, st, nullptr);
        auto acc1               = std::make_unique<Eval::NNUE::AccumulatorStack>();
        auto [psqt, positional] = network.evaluate(pos, *acc1, *caches);
        Value raw               = psqt + positional;
        auto  acc2              = std::make_unique<Eval::NNUE::AccumulatorStack>();
        Value fin               = evaluate(network, pos, *acc2, *caches, VALUE_ZERO);
        pos.undo_move(m);
        ss << "nnuemove " << UCIEngine::move(m, pos.is_chess960()) << " final " << -fin
           << " raw " << -raw << "\n";
    }
    ss << "nnuemoves done";
    return ss.str();
}

}  // namespace Stockfish
'''
open(p, 'w').write(s)

edit('engine.h', '    void trace_eval() const;', '    void trace_eval() const;\n    void move_evals() const;')
edit('engine.cpp', 'const OptionsMap& Engine::get_options() const', '''void Engine::move_evals() const {
    StateListPtr states(new std::deque<StateInfo>(1));
    Position     p;
    p.set(pos.fen(), options["UCI_Chess960"], &states->back());
    verify_network();
    sync_cout << Eval::move_evals(p, *network) << sync_endl;
}

const OptionsMap& Engine::get_options() const''')
edit('uci.cpp', '''        else if (token == "eval")
            engine.trace_eval();''', '''        else if (token == "eval")
            engine.trace_eval();
        else if (token == "nnuemoves")
            engine.move_evals();''')
print("patched")
