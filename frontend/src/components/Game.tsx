'use client';

import { useState, useEffect, useRef, useCallback } from 'react';
import Board from './Board';
import AIControls from './AIControls';
import AIVisualizer from './AIVisualizer';
import StatsPanel from './StatsPanel';
import { GameEngine } from '../lib/game-engine';
import { aiModel, ModelState, type ModelPrediction } from '../lib/ai/cnn-model';
import { predictHeuristicMove } from '../lib/ai/heuristic';
import { DIRECTION_NAMES, type Direction } from '../lib/types';

interface GameStats {
  movesPlayed: number;
  maxTile: number;
  avgConfidence: number;
  totalGames: number;
}

interface AIModelStatus {
  state: ModelState;
  error: string | null;
  lastPrediction: ModelPrediction | null;
}

const MOVE_NAMES = [0, 1, 2, 3].map(
  direction => DIRECTION_NAMES[direction as Direction]
);

export default function Game() {
  const gameEngineRef = useRef<GameEngine | null>(null);
  const [board, setBoard] = useState<number[][]>([]);
  const [score, setScore] = useState(0);
  const [gameOver, setGameOver] = useState(false);
  const [aiEnabled, setAiEnabled] = useState(false);
  const [aiSpeed, setAiSpeed] = useState(500);
  const [aiThinking, setAiThinking] = useState(false);
  const [stats, setStats] = useState<GameStats>({
    movesPlayed: 0,
    maxTile: 2,
    avgConfidence: 0,
    totalGames: 0
  });

  const [modelStatus, setModelStatus] = useState<AIModelStatus>({
    state: ModelState.UNLOADED,
    error: null,
    lastPrediction: null
  });

  // Running tally behind the confidence stat: how strongly the move search
  // preferred the move it played, averaged over the game.
  const confidenceRef = useRef({ total: 0, count: 0 });

  const updateGameState = useCallback(() => {
    if (!gameEngineRef.current) return;

    const gameState = gameEngineRef.current.getGameState();
    setBoard(gameState.board);
    setScore(gameState.score);
    setGameOver(gameState.gameOver);
    setStats(prev => ({
      ...prev,
      maxTile: Math.max(prev.maxTile, gameState.maxTile)
    }));
  }, []);

  // Initialize game engine and board
  useEffect(() => {
    gameEngineRef.current = new GameEngine();
    updateGameState();
  }, [updateGameState]);

  // Load AI model on component mount
  useEffect(() => {
    const loadModel = async () => {
      console.log('🤖 Attempting to load AI model...');
      setModelStatus(prev => ({ ...prev, state: ModelState.LOADING }));

      try {
        const result = await aiModel.loadModel();

        if (result.success) {
          console.log('✅ AI model loaded successfully:', result.modelInfo);
          setModelStatus({
            state: ModelState.LOADED,
            error: null,
            lastPrediction: null
          });
        } else {
          console.log('❌ Failed to load AI model:', result.error);
          console.log('↩️  Falling back to the built-in heuristic player.');
          setModelStatus({
            state: ModelState.ERROR,
            error: result.error || 'Unknown error',
            lastPrediction: null
          });
        }
      } catch (error) {
        console.error('❌ Error loading AI model:', error);
        setModelStatus({
          state: ModelState.ERROR,
          error: error instanceof Error ? error.message : 'Unknown error',
          lastPrediction: null
        });
      }
    };

    loadModel();
  }, []);

  const resetGame = useCallback(() => {
    if (!gameEngineRef.current) return;

    gameEngineRef.current.reset();
    confidenceRef.current = { total: 0, count: 0 };
    updateGameState();
    setModelStatus(prev => ({ ...prev, lastPrediction: null }));
    setStats(prev => ({
      ...prev,
      totalGames: prev.totalGames + 1,
      movesPlayed: 0,
      avgConfidence: 0
    }));
  }, [updateGameState]);

  /**
   * Ask whichever player is available for a move.
   *
   * The CNN is used once it has loaded; until then (or if no converted model
   * has been placed in public/model) the heuristic keeps the AI usable.
   */
  const predict = useCallback(
    async (
      currentBoard: number[][],
      validMoves: number[]
    ): Promise<ModelPrediction> => {
      if (aiModel.isReady()) {
        return aiModel.predictMove(currentBoard, validMoves);
      }
      return predictHeuristicMove(currentBoard, validMoves);
    },
    []
  );

  // Test AI prediction with current board
  const testAIPrediction = async () => {
    if (!gameEngineRef.current) return;

    try {
      const gameState = gameEngineRef.current.getGameState();
      const validMoves = gameEngineRef.current.getValidMoves();

      if (validMoves.length === 0) {
        console.log('❌ Cannot test AI: no valid moves (game over)');
        return;
      }

      console.log('🧠 Testing AI prediction...');
      console.log('Current board:', gameState.board);
      console.log('Valid moves:', validMoves);

      const prediction = await predict(gameState.board, validMoves);

      console.log('🎯 AI Prediction:', {
        move: prediction.move,
        moveName: MOVE_NAMES[prediction.move],
        confidence: `${(prediction.confidence * 100).toFixed(1)}%`,
        value: prediction.value.toFixed(3),
        policy: prediction.policy.map(p => `${(p * 100).toFixed(1)}%`)
      });

      setModelStatus(prev => ({
        ...prev,
        lastPrediction: prediction
      }));

    } catch (error) {
      console.error('❌ AI prediction error:', error);
      setModelStatus(prev => ({
        ...prev,
        error: error instanceof Error ? error.message : 'Prediction failed'
      }));
    }
  };

  const makeMove = useCallback((direction: number) => {
    if (!gameEngineRef.current || gameOver) return;

    const moved = gameEngineRef.current.move(direction);
    if (moved) {
      updateGameState();
      setStats(prev => ({
        ...prev,
        movesPlayed: prev.movesPlayed + 1
      }));
    }
  }, [gameOver, updateGameState]);

  // Drive the game while the AI is enabled: predict a move, play it, wait for
  // the configured interval, repeat.
  useEffect(() => {
    if (!aiEnabled || gameOver) {
      setAiThinking(false);
      return;
    }

    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const playMove = async () => {
      const engine = gameEngineRef.current;
      if (!engine || cancelled) return;

      const validMoves = engine.getValidMoves();
      if (validMoves.length === 0) {
        updateGameState();
        return;
      }

      setAiThinking(true);

      try {
        const prediction = await predict(engine.getBoard(), validMoves);
        if (cancelled) return;

        confidenceRef.current.total += prediction.confidence;
        confidenceRef.current.count += 1;
        const { total, count } = confidenceRef.current;

        engine.move(prediction.move);
        updateGameState();

        setModelStatus(prev => ({ ...prev, lastPrediction: prediction }));
        setStats(prev => ({
          ...prev,
          movesPlayed: prev.movesPlayed + 1,
          avgConfidence: (total / count) * 100
        }));
      } catch (error) {
        console.error('❌ AI move failed:', error);
        if (!cancelled) {
          setAiEnabled(false);
          setModelStatus(prev => ({
            ...prev,
            error: error instanceof Error ? error.message : 'AI move failed'
          }));
        }
        return;
      } finally {
        if (!cancelled) setAiThinking(false);
      }

      // Schedule the next move only after this one resolved, so a slow
      // prediction cannot pile up a backlog of queued moves.
      timer = setTimeout(playMove, aiSpeed);
    };

    timer = setTimeout(playMove, aiSpeed);

    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [aiEnabled, gameOver, aiSpeed, predict, updateGameState]);

  // Handle keyboard input for manual play
  useEffect(() => {
    const handleKeyPress = (event: KeyboardEvent) => {
      if (aiEnabled) return; // Don't handle keys when AI is playing

      const directions: Record<string, number> = {
        ArrowUp: 0,
        ArrowRight: 1,
        ArrowDown: 2,
        ArrowLeft: 3
      };

      const direction = directions[event.key];
      if (direction === undefined) return;

      // Only swallow the keys the game actually uses, so the page stays
      // scrollable and other shortcuts keep working.
      event.preventDefault();
      makeMove(direction);
    };

    window.addEventListener('keydown', handleKeyPress);
    return () => window.removeEventListener('keydown', handleKeyPress);
  }, [aiEnabled, makeMove]);

  const usingHeuristic = modelStatus.state !== ModelState.LOADED;
  const visualizerPrediction = modelStatus.lastPrediction
    ? {
        move: modelStatus.lastPrediction.move,
        confidence: modelStatus.lastPrediction.confidence,
        value: modelStatus.lastPrediction.value,
        moveScores: modelStatus.lastPrediction.policy.map((score, index) => ({
          direction: MOVE_NAMES[index],
          score
        }))
      }
    : null;

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-900 to-gray-800 text-white p-8">
      <div className="max-w-7xl mx-auto">
        <h1 className="text-5xl font-bold text-center mb-8">
          2048 AI - CNN Edition
        </h1>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
          {/* Game Board */}
          <div className="lg:col-span-2">
            <Board board={board} score={score} />

            <div className="mt-4 flex gap-4 justify-center flex-wrap">
              <button
                onClick={resetGame}
                className="px-6 py-2 bg-blue-600 rounded-lg hover:bg-blue-700 transition"
              >
                New Game
              </button>
              <button
                onClick={() => setAiEnabled(!aiEnabled)}
                disabled={gameOver}
                className={`px-6 py-2 rounded-lg transition ${
                  gameOver
                    ? 'bg-gray-600 cursor-not-allowed'
                    : aiEnabled
                      ? 'bg-red-600 hover:bg-red-700'
                      : 'bg-green-600 hover:bg-green-700'
                }`}
              >
                {aiEnabled ? 'Stop AI' : 'Start AI'}
              </button>
              <button
                onClick={testAIPrediction}
                disabled={gameOver}
                className={`px-6 py-2 rounded-lg transition ${
                  gameOver
                    ? 'bg-gray-600 cursor-not-allowed'
                    : 'bg-purple-600 hover:bg-purple-700'
                }`}
              >
                Test AI Prediction
              </button>
            </div>

            {/* AI Model Status */}
            <div className="mt-4 text-center">
              <div className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-gray-700">
                <span className="text-sm font-medium">AI Model:</span>
                <span className={`text-sm font-bold ${
                  modelStatus.state === ModelState.LOADED ? 'text-green-400' :
                  modelStatus.state === ModelState.LOADING ? 'text-yellow-400' :
                  modelStatus.state === ModelState.ERROR ? 'text-red-400' :
                  'text-gray-400'
                }`}>
                  {modelStatus.state.toUpperCase()}
                </span>
                {usingHeuristic && modelStatus.state !== ModelState.LOADING && (
                  <span className="text-xs text-gray-300">
                    (using heuristic player)
                  </span>
                )}
              </div>
              {usingHeuristic && modelStatus.state === ModelState.ERROR && (
                <p className="mt-2 text-xs text-gray-400">
                  No trained model found in <code>public/model</code>. Train one with{' '}
                  <code>training/train_cnn.py</code> and convert it with{' '}
                  <code>convert_to_tfjs.py --copy-to-frontend</code>.
                </p>
              )}
            </div>

            {gameOver && (
              <div className="mt-4 text-center">
                <h2 className="text-3xl font-bold text-red-400">
                  Game Over!
                </h2>
                <p className="text-xl mt-2">Final Score: {score}</p>
                <p className="text-lg">Max Tile: {stats.maxTile}</p>
              </div>
            )}
          </div>

          {/* AI Controls and Visualization */}
          <div className="space-y-6">
            <AIControls
              aiEnabled={aiEnabled}
              aiSpeed={aiSpeed}
              onSpeedChange={setAiSpeed}
              onToggleAI={() => setAiEnabled(!aiEnabled)}
            />

            <AIVisualizer
              prediction={visualizerPrediction}
              thinking={aiThinking}
            />

            <StatsPanel stats={stats} />
          </div>
        </div>
      </div>
    </div>
  );
}
