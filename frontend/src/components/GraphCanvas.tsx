import React, { useEffect, useRef } from "react";
import type { GraphEdge, GraphNode } from "../types";

interface SimNode extends GraphNode {
  x: number;
  y: number;
  vx: number;
  vy: number;
}

interface GraphCanvasProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedNodeId: string | null;
  onSelectNode: (node: GraphNode | null) => void;
  resetSignal: number;
}

export const GraphCanvas: React.FC<GraphCanvasProps> = ({
  nodes,
  edges,
  selectedNodeId,
  onSelectNode,
  resetSignal,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const simNodesRef = useRef<SimNode[]>([]);
  const simMapRef = useRef<Map<string, SimNode>>(new Map());
  const hoveredIdRef = useRef<string | null>(null);
  const selectedIdRef = useRef<string | null>(selectedNodeId);
  const transformRef = useRef({ x: 0, y: 0, scale: 1 });
  const dragRef = useRef<{
    type: "pan" | "node" | null;
    node: SimNode | null;
    startX: number;
    startY: number;
    moved: boolean;
  }>({ type: null, node: null, startX: 0, startY: 0, moved: false });

  selectedIdRef.current = selectedNodeId;

  useEffect(() => {
    const count = Math.max(nodes.length, 1);
    const radius = Math.min(340, 80 + Math.sqrt(count) * 26);

    const existing = simMapRef.current;
    const nextNodes: SimNode[] = nodes.map((n, idx) => {
      const prev = existing.get(n.id);
      if (prev) {
        return { ...n, x: prev.x, y: prev.y, vx: prev.vx * 0.3, vy: prev.vy * 0.3 };
      }
      const angle = (idx / count) * Math.PI * 2;
      const r = radius * (0.45 + 0.55 * ((idx * 37) % 100) / 100);
      return {
        ...n,
        x: Math.cos(angle) * r,
        y: Math.sin(angle) * r,
        vx: 0,
        vy: 0,
      };
    });

    const nextMap = new Map<string, SimNode>();
    for (const n of nextNodes) nextMap.set(n.id, n);
    simNodesRef.current = nextNodes;
    simMapRef.current = nextMap;
  }, [nodes]);

  useEffect(() => {
    transformRef.current = { x: 0, y: 0, scale: 1 };
  }, [resetSignal]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let animId = 0;
    let tick = 0;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    window.addEventListener("resize", resize);

    const nodeRadius = (n: SimNode) => {
      if (n.type === "note") return Math.min(12, 4.2 + Math.sqrt(n.degree) * 1.15);
      if (n.type === "tag") return 4.2;
      if (n.type === "folder") return 5.0;
      return 3.5;
    };

    const stepPhysics = () => {
      const sNodes = simNodesRef.current;
      const sMap = simMapRef.current;
      const nCount = sNodes.length;
      if (nCount === 0) return;

      const alpha = tick < 220 ? Math.max(0.06, 1 - tick / 220) : 0.04;
      tick++;

      // Repulsion (spatial O(N^2) capped nicely for <= 350 nodes)
      const repulsion = 2600;
      for (let i = 0; i < nCount; i++) {
        const a = sNodes[i];
        // Mild gravity toward center
        a.vx -= a.x * 0.0028 * alpha;
        a.vy -= a.y * 0.0028 * alpha;

        for (let j = i + 1; j < nCount; j++) {
          const b = sNodes[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const distSq = dx * dx + dy * dy + 16;
          if (distSq > 95000) continue;
          const force = (repulsion * alpha) / distSq;
          const invDist = 1 / Math.sqrt(distSq);
          const fx = dx * invDist * force;
          const fy = dy * invDist * force;
          a.vx += fx;
          a.vy += fy;
          b.vx -= fx;
          b.vy -= fy;
        }
      }

      // Edge spring attraction
      for (const e of edges) {
        const src = sMap.get(e.source);
        const dst = sMap.get(e.target);
        if (!src || !dst) continue;
        const targetDist = e.relationship === "LINKS_TO" ? 85 : 105;
        const dx = dst.x - src.x;
        const dy = dst.y - src.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        const k = e.relationship === "LINKS_TO" ? 0.045 : 0.025;
        const pull = (dist - targetDist) * k * alpha;
        const fx = (dx / dist) * pull;
        const fy = (dy / dist) * pull;
        src.vx += fx;
        src.vy += fy;
        dst.vx -= fx;
        dst.vy -= fy;
      }

      for (const n of sNodes) {
        if (dragRef.current.type === "node" && dragRef.current.node?.id === n.id) {
          n.vx = 0;
          n.vy = 0;
          continue;
        }
        n.vx *= 0.82;
        n.vy *= 0.82;
        n.x += Math.max(-18, Math.min(18, n.vx));
        n.y += Math.max(-18, Math.min(18, n.vy));
      }
    };

    const draw = () => {
      const rect = canvas.getBoundingClientRect();
      const w = rect.width;
      const h = rect.height;

      ctx.clearRect(0, 0, w, h);

      const { x: tx, y: ty, scale } = transformRef.current;
      const activeId = hoveredIdRef.current || selectedIdRef.current;
      const connected = new Set<string>();
      if (activeId) {
        connected.add(activeId);
        for (const e of edges) {
          if (e.source === activeId) connected.add(e.target);
          if (e.target === activeId) connected.add(e.source);
        }
      }

      ctx.save();
      ctx.translate(w / 2 + tx, h / 2 + ty);
      ctx.scale(scale, scale);

      const sMap = simMapRef.current;

      // Draw edges
      for (const e of edges) {
        const src = sMap.get(e.source);
        const dst = sMap.get(e.target);
        if (!src || !dst) continue;

        const isHighlighted =
          activeId !== null && (e.source === activeId || e.target === activeId);
        const dimmed = activeId !== null && !isHighlighted;

        ctx.beginPath();
        ctx.moveTo(src.x, src.y);
        ctx.lineTo(dst.x, dst.y);

        if (e.relationship === "LINKS_TO") {
          ctx.strokeStyle = isHighlighted
            ? "rgba(244, 244, 245, 0.72)"
            : dimmed
              ? "rgba(255, 255, 255, 0.04)"
              : "rgba(255, 255, 255, 0.22)";
          ctx.lineWidth = isHighlighted ? 1.5 / scale : 1 / scale;
          ctx.setLineDash([]);
        } else {
          ctx.strokeStyle = isHighlighted
            ? "rgba(212, 212, 216, 0.45)"
            : dimmed
              ? "rgba(255, 255, 255, 0.025)"
              : "rgba(255, 255, 255, 0.09)";
          ctx.lineWidth = 0.8 / scale;
          ctx.setLineDash([3 / scale, 3 / scale]);
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);

      // Draw nodes
      for (const n of simNodesRef.current) {
        const r = nodeRadius(n);
        const isSelected = selectedIdRef.current === n.id;
        const isHovered = hoveredIdRef.current === n.id;
        const isNeighbor = connected.has(n.id);
        const dimmed = activeId !== null && !isNeighbor;

        ctx.beginPath();
        if (n.type === "tag") {
          // Diamond
          ctx.moveTo(n.x, n.y - r);
          ctx.lineTo(n.x + r, n.y);
          ctx.lineTo(n.x, n.y + r);
          ctx.lineTo(n.x - r, n.y);
          ctx.closePath();
          ctx.fillStyle = dimmed ? "rgba(161, 161, 170, 0.14)" : "rgba(161, 161, 170, 0.55)";
          ctx.fill();
        } else if (n.type === "folder") {
          ctx.rect(n.x - r, n.y - r, r * 2, r * 2);
          ctx.strokeStyle = dimmed ? "rgba(161, 161, 170, 0.14)" : "rgba(212, 212, 216, 0.55)";
          ctx.lineWidth = 1.2 / scale;
          ctx.stroke();
        } else if (n.type === "unresolved_reference" || n.type === "attachment") {
          ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
          ctx.strokeStyle = dimmed ? "rgba(113, 113, 122, 0.12)" : "rgba(161, 161, 170, 0.45)";
          ctx.lineWidth = 1 / scale;
          ctx.stroke();
        } else {
          // Note node
          ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
          ctx.fillStyle = isSelected || isHovered
            ? "#ffffff"
            : dimmed
              ? "rgba(228, 228, 231, 0.14)"
              : "rgba(244, 244, 245, 0.88)";
          ctx.fill();
        }

        if (isSelected || isHovered) {
          ctx.beginPath();
          ctx.arc(n.x, n.y, r + 4 / scale, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(255, 255, 255, 0.65)";
          ctx.lineWidth = 1.2 / scale;
          ctx.stroke();
        }

        const showLabel =
          isSelected ||
          isHovered ||
          (activeId !== null && isNeighbor && scale > 0.6) ||
          (scale > 1.15 && n.type === "note") ||
          (n.type === "note" && n.degree >= 6 && scale > 0.65);

        if (showLabel) {
          const fontSize = Math.max(9.5, 11.5 / Math.sqrt(scale));
          ctx.font = `500 ${fontSize}px Geist, system-ui, sans-serif`;
          ctx.textAlign = "center";
          ctx.fillStyle = isSelected || isHovered
            ? "#ffffff"
            : dimmed
              ? "rgba(161, 161, 170, 0.25)"
              : "rgba(228, 228, 231, 0.85)";
          ctx.fillText(
            n.label.length > 28 ? `${n.label.slice(0, 26)}…` : n.label,
            n.x,
            n.y + r + fontSize + 2 / scale,
          );
        }
      }

      ctx.restore();
    };

    const loop = () => {
      stepPhysics();
      draw();
      animId = requestAnimationFrame(loop);
    };
    animId = requestAnimationFrame(loop);

    const screenToWorld = (clientX: number, clientY: number) => {
      const rect = canvas.getBoundingClientRect();
      const { x, y, scale } = transformRef.current;
      return {
        x: (clientX - rect.left - rect.width / 2 - x) / scale,
        y: (clientY - rect.top - rect.height / 2 - y) / scale,
      };
    };

    const findNodeAt = (wx: number, wy: number): SimNode | null => {
      const hitPad = 7 / transformRef.current.scale;
      for (let i = simNodesRef.current.length - 1; i >= 0; i--) {
        const n = simNodesRef.current[i];
        const r = nodeRadius(n) + hitPad;
        const dx = wx - n.x;
        const dy = wy - n.y;
        if (dx * dx + dy * dy <= r * r) return n;
      }
      return null;
    };

    const onMouseDown = (e: MouseEvent) => {
      const { x, y } = screenToWorld(e.clientX, e.clientY);
      const hit = findNodeAt(x, y);
      dragRef.current = {
        type: hit ? "node" : "pan",
        node: hit,
        startX: e.clientX,
        startY: e.clientY,
        moved: false,
      };
    };

    const onMouseMove = (e: MouseEvent) => {
      const drag = dragRef.current;
      if (drag.type === "pan") {
        const dx = e.clientX - drag.startX;
        const dy = e.clientY - drag.startY;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) drag.moved = true;
        transformRef.current.x += dx;
        transformRef.current.y += dy;
        drag.startX = e.clientX;
        drag.startY = e.clientY;
        return;
      }
      if (drag.type === "node" && drag.node) {
        drag.moved = true;
        const { x, y } = screenToWorld(e.clientX, e.clientY);
        drag.node.x = x;
        drag.node.y = y;
        return;
      }

      const { x, y } = screenToWorld(e.clientX, e.clientY);
      const hit = findNodeAt(x, y);
      hoveredIdRef.current = hit ? hit.id : null;
      canvas.style.cursor = hit ? "pointer" : "grab";
    };

    const onMouseUp = () => {
      const drag = dragRef.current;
      if (!drag.moved) {
        onSelectNode(drag.node || null);
      }
      dragRef.current = { type: null, node: null, startX: 0, startY: 0, moved: false };
    };

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      const next = Math.min(3.5, Math.max(0.25, transformRef.current.scale * factor));
      transformRef.current.scale = next;
    };

    canvas.addEventListener("mousedown", onMouseDown);
    window.addEventListener("mousemove", onMouseMove);
    window.addEventListener("mouseup", onMouseUp);
    canvas.addEventListener("wheel", onWheel, { passive: false });

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", resize);
      canvas.removeEventListener("mousedown", onMouseDown);
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("mouseup", onMouseUp);
      canvas.removeEventListener("wheel", onWheel);
    };
  }, [edges, onSelectNode]);

  return (
    <canvas
      ref={canvasRef}
      style={{ width: "100%", height: "100%", display: "block" }}
    />
  );
};
