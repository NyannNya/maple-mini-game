// Monster Pyramid solver: board logic + Monte Carlo move evaluation.
// Types 0-4 = normal monsters (7 each), 5 = Balrog/special (1 total).
// Board: 8 rows bottom->top, sizes 8,7,6,5,4,3,2,1 = 36 cells.
// Cell (r,i) sits on (r-1,i) and (r-1,i+1).
(function (global) {
  'use strict';
  const ROWS = [8, 7, 6, 5, 4, 3, 2, 1];
  const SPECIAL = 5;
  const TOTAL = [7, 7, 7, 7, 7, 1];

  function emptyBoard() { return ROWS.map(n => Array(n).fill(-1)); }
  function cloneBoard(b) { return b.map(r => r.slice()); }

  function supports(board, r, i) {
    if (r === 0) return [];
    return [board[r - 1][i], board[r - 1][i + 1]];
  }

  // Can `type` be placed at (r,i)?
  function legal(board, r, i, type) {
    if (board[r][i] !== -1) return false;
    if (r === 0) return true;
    const [a, b] = supports(board, r, i);
    if (a === -1 || b === -1) return false;
    if (a === SPECIAL || b === SPECIAL) return false; // nothing above Balrog
    if (type === SPECIAL) return true;
    return a === type || b === type;
  }

  // All legal moves for a hand (counts[6]) -> [{r,i,type}]
  function legalMoves(board, hand) {
    const moves = [];
    for (let r = 0; r < 8; r++) for (let i = 0; i < ROWS[r]; i++) {
      if (board[r][i] !== -1) continue;
      for (let t = 0; t < 6; t++) if (hand[t] > 0 && legal(board, r, i, t)) moves.push({ r, i, type: t });
    }
    return moves;
  }

  // Frontier: empty cells that are placeable (supports filled, no Balrog below),
  // with the set of normal types allowed there.
  function frontier(board) {
    const cells = [];
    for (let r = 0; r < 8; r++) for (let i = 0; i < ROWS[r]; i++) {
      if (board[r][i] !== -1) continue;
      if (r === 0) { cells.push({ r, i, types: [0, 1, 2, 3, 4] }); continue; }
      const [a, b] = supports(board, r, i);
      if (a === -1 || b === -1 || a === SPECIAL || b === SPECIAL) continue;
      cells.push({ r, i, types: [...new Set([a, b])] });
    }
    return cells;
  }

  // Remaining unseen pool given board + my hand.
  function unseenPool(board, myHand) {
    const pool = TOTAL.slice();
    for (const row of board) for (const c of row) if (c >= 0) pool[c]--;
    for (let t = 0; t < 6; t++) pool[t] -= myHand[t];
    return pool;
  }

  function shuffle(a, rng) {
    for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
    return a;
  }

  // Sample opponent hands from unseen pool. oppSizes: [n1, n2] cards remaining.
  function sampleHands(pool, oppSizes, rng) {
    const cards = [];
    for (let t = 0; t < 6; t++) for (let k = 0; k < pool[t]; k++) cards.push(t);
    shuffle(cards, rng);
    const hands = [];
    let idx = 0;
    for (const n of oppSizes) {
      const h = [0, 0, 0, 0, 0, 0];
      for (let k = 0; k < n && idx < cards.length; k++) h[cards[idx++]]++;
      hands.push(h);
    }
    return hands;
  }

  // Heuristic value of a move for the mover, given all hands (perfect info sim).
  // Hot path: place in-place, scan frontier, restore. No cloning.
  function moveScore(board, hands, me, move) {
    board[move.r][move.i] = move.type;
    const myHand = hands[me];
    let score = 10 + move.r * 0.8 + 0.4 * myHand[move.type];
    const iHaveSpecial = myHand[SPECIAL] - (move.type === SPECIAL ? 1 : 0) > 0;
    for (let r = 0; r < 8; r++) {
      const row = board[r];
      for (let i = 0; i < ROWS[r]; i++) {
        if (row[i] !== -1) continue;
        let a, b;
        if (r === 0) { a = -2; b = -2; }
        else {
          a = board[r - 1][i]; b = board[r - 1][i + 1];
          if (a === -1 || b === -1 || a === SPECIAL || b === SPECIAL) continue;
        }
        let iCan = iHaveSpecial, oppCan = false;
        for (let t = 0; t < 5; t++) {
          if (r > 0 && t !== a && t !== b) continue;
          const mine = myHand[t] - (t === move.type ? 1 : 0);
          if (mine > 0) { iCan = true; score += 1.2 + 0.3 * Math.min(mine, 3); }
          for (let p = 0; p < 3; p++) if (p !== me && hands[p][t] > 0) { oppCan = true; break; }
        }
        if (oppCan && !iCan) score -= 1.5;
      }
    }
    if (move.type === SPECIAL) {
      let filled = 0;
      for (const row of board) for (const c of row) if (c >= 0) filled++;
      score += (filled > 18 ? 4 : -6) - move.r;
    }
    board[move.r][move.i] = -1;
    return score;
  }

  function chooseMove(board, hands, me, rng, epsilon) {
    const moves = legalMoves(board, hands[me]);
    if (!moves.length) return null;
    if (rng() < epsilon) return moves[Math.floor(rng() * moves.length)];
    let best = null, bestScore = -Infinity;
    for (const m of moves) {
      const s = moveScore(board, hands, me, m) + rng() * 0.5;
      if (s > bestScore) { bestScore = s; best = m; }
    }
    return best;
  }

  // Simulate rest of round. players 0=me,1,2 opponents. turn = next player.
  // scores: placements so far. Returns final scores.
  function simulate(board, hands, scores, turn, rng) {
    const b = cloneBoard(board);
    const h = hands.map(x => x.slice());
    const s = scores.slice();
    let passes = 0;
    while (passes < 3) {
      const m = chooseMove(b, h, turn, rng, 0.15);
      if (!m) { passes++; }
      else {
        passes = 0;
        b[m.r][m.i] = m.type;
        h[turn][m.type]--;
        s[turn]++;
        if (h[turn].every(x => x === 0)) break; // emptied hand ends round
      }
      turn = (turn + 1) % 3;
    }
    return s;
  }

  // Evaluate each of my legal moves by Monte Carlo over opponent hands.
  // Time-budgeted: iterations run until target or deadline (min 30), so the
  // answer always lands well inside the game's 10-second turn timer.
  // Opponent hands are sampled once per iteration and reused across moves.
  function evaluateMoves(state, sims, rng, deadlineMs) {
    sims = sims || 300;
    rng = rng || Math.random;
    deadlineMs = deadlineMs || 900;
    const moves = legalMoves(state.board, state.myHand);
    const pool = unseenPool(state.board, state.myHand);
    const acc = moves.map(() => ({ win: 0, tie: 0, diff: 0, my: 0 }));
    const t0 = Date.now();
    let iter = 0;
    while (iter < sims) {
      const oppHands = sampleHands(pool, state.oppSizes, rng);
      for (let mi = 0; mi < moves.length; mi++) {
        const move = moves[mi];
        const b = cloneBoard(state.board);
        b[move.r][move.i] = move.type;
        const myHand = state.myHand.slice(); myHand[move.type]--;
        const scores = state.scores.slice(); scores[0]++;
        let final = scores;
        if (!myHand.every(x => x === 0)) {
          final = simulate(b, [myHand, oppHands[0], oppHands[1]], scores, state.nextTurnAfterMe, rng);
        }
        const bestOpp = Math.max(final[1], final[2]);
        if (final[0] > bestOpp) acc[mi].win++;
        else if (final[0] === bestOpp) acc[mi].tie++;
        acc[mi].diff += final[0] - bestOpp;
        acc[mi].my += final[0];
      }
      iter++;
      if (iter >= 30 && Date.now() - t0 > deadlineMs) break;
    }
    const results = moves.map((move, mi) => ({
      move,
      winRate: acc[mi].win / iter,
      tieRate: acc[mi].tie / iter,
      avgDiff: acc[mi].diff / iter,
      avgMyScore: acc[mi].my / iter,
      sims: iter,
      // ranking key: win first, then margin
      key: acc[mi].win / iter + 0.5 * (acc[mi].tie / iter) + 0.02 * (acc[mi].diff / iter),
    }));
    results.sort((a, b) => b.key - a.key);
    return results;
  }

  const api = { ROWS, SPECIAL, TOTAL, emptyBoard, cloneBoard, legal, legalMoves, frontier, unseenPool, sampleHands, simulate, evaluateMoves };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  global.Pyramid = api;
})(typeof window !== 'undefined' ? window : globalThis);
