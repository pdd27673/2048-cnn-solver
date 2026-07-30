// Types and interfaces
export interface GameState {
  board: number[][];
  score: number;
  gameOver: boolean;
  maxTile: number;
}

export interface Position {
  row: number;
  col: number;
}

export interface MoveResult {
  board: number[][];
  scoreGained: number;
  moved: boolean;
}

/**
 * Collapse a single line of tiles towards index 0, merging equal neighbours.
 *
 * Every direction reduces to this one operation: rows are fed in as-is for a
 * left move and reversed for a right move, columns likewise for up and down.
 */
function collapseLine(line: number[]): { line: number[]; scoreGained: number } {
  const tiles = line.filter(value => value !== 0);
  const merged: number[] = [];
  let scoreGained = 0;

  for (let i = 0; i < tiles.length; i++) {
    // A tile that has just been formed by a merge cannot merge again on the
    // same move, so consume both operands and skip ahead.
    if (i < tiles.length - 1 && tiles[i] === tiles[i + 1]) {
      const mergedValue = tiles[i] * 2;
      merged.push(mergedValue);
      scoreGained += mergedValue;
      i++;
    } else {
      merged.push(tiles[i]);
    }
  }

  while (merged.length < line.length) {
    merged.push(0);
  }

  return { line: merged, scoreGained };
}

/**
 * Apply a move to a board without touching any game state.
 *
 * 0: up, 1: right, 2: down, 3: left
 */
export function applyMove(board: number[][], direction: number): MoveResult {
  const next = board.map(row => [...row]);
  let scoreGained = 0;

  const horizontal = direction === 1 || direction === 3;
  const reversed = direction === 1 || direction === 2;

  for (let index = 0; index < 4; index++) {
    const line = horizontal
      ? [...next[index]]
      : [next[0][index], next[1][index], next[2][index], next[3][index]];

    if (reversed) line.reverse();

    const collapsed = collapseLine(line);
    scoreGained += collapsed.scoreGained;

    const result = reversed ? collapsed.line.reverse() : collapsed.line;

    if (horizontal) {
      next[index] = result;
    } else {
      for (let row = 0; row < 4; row++) {
        next[row][index] = result[row];
      }
    }
  }

  const moved = next.some((row, i) => row.some((value, j) => value !== board[i][j]));

  return { board: next, scoreGained, moved };
}

export class GameEngine {
  private board: number[][];
  private score: number;
  private moveHistory: number[];

  constructor() {
    this.board = Array(4).fill(null).map(() => Array(4).fill(0));
    this.score = 0;
    this.moveHistory = [];
    this.addRandomTile();
    this.addRandomTile();
  }

  private addRandomTile(): boolean {
    const emptyCells: Position[] = [];
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        if (this.board[i][j] === 0) {
          emptyCells.push({ row: i, col: j });
        }
      }
    }

    if (emptyCells.length === 0) return false;

    const randomCell = emptyCells[Math.floor(Math.random() * emptyCells.length)];
    this.board[randomCell.row][randomCell.col] = Math.random() < 0.9 ? 2 : 4;
    return true;
  }

  move(direction: number): boolean {
    // 0: up, 1: right, 2: down, 3: left
    if (direction < 0 || direction > 3) return false;

    const result = applyMove(this.board, direction);
    if (!result.moved) return false;

    this.board = result.board;
    this.score += result.scoreGained;
    this.moveHistory.push(direction);
    this.addRandomTile();
    return true;
  }

  /**
   * Directions that would change the board.
   *
   * This is a pure query: it simulates each move on a copy rather than playing
   * it for real, so it never spawns a tile, bumps the score, or appends to the
   * move history the way a play-and-rollback would.
   */
  getValidMoves(): number[] {
    const valid: number[] = [];
    for (let direction = 0; direction < 4; direction++) {
      if (applyMove(this.board, direction).moved) {
        valid.push(direction);
      }
    }
    return valid;
  }

  isGameOver(): boolean {
    return this.getValidMoves().length === 0;
  }

  getMaxTile(): number {
    return Math.max(...this.board.flat());
  }

  getBoard(): number[][] {
    return this.board.map(row => [...row]);
  }

  getScore(): number {
    return this.score;
  }

  getMoveHistory(): number[] {
    return [...this.moveHistory];
  }

  getGameState(): GameState {
    return {
      board: this.getBoard(),
      score: this.score,
      gameOver: this.isGameOver(),
      maxTile: this.getMaxTile()
    };
  }

  reset(): void {
    this.board = Array(4).fill(null).map(() => Array(4).fill(0));
    this.score = 0;
    this.moveHistory = [];
    this.addRandomTile();
    this.addRandomTile();
  }
}
