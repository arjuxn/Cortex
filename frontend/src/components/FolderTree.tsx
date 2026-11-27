import React, { useMemo, useState } from "react";
import { ChevronDown, ChevronRight, Folder } from "lucide-react";

export interface FolderEntry {
  path: string;
  count?: number;
}

interface FolderNode {
  name: string;
  path: string;
  count?: number;
  children: FolderNode[];
}

interface FolderTreeProps {
  folders: FolderEntry[];
  selectedPath: string;
  onSelect: (path: string) => void;
  showCounts?: boolean;
}

function makeTree(entries: FolderEntry[]): FolderNode[] {
  const nodes = new Map<string, FolderNode>();

  for (const entry of entries) {
    const segments = entry.path.split("/").filter(Boolean);
    let parent: FolderNode | undefined;

    for (let index = 0; index < segments.length; index += 1) {
      const path = segments.slice(0, index + 1).join("/");
      let node = nodes.get(path);
      if (!node) {
        node = { name: segments[index], path, children: [] };
        nodes.set(path, node);
        if (parent) parent.children.push(node);
      }
      if (index === segments.length - 1) node.count = entry.count;
      parent = node;
    }
  }

  const sortNodes = (items: FolderNode[]): FolderNode[] => items
    .sort((left, right) => left.name.localeCompare(right.name))
    .map((item) => ({ ...item, children: sortNodes(item.children) }));

  return sortNodes([...nodes.values()].filter((node) => !node.path.includes("/")));
}

/** A deliberately collapsed folder tree: a vault starts readable, not exhaustive. */
export const FolderTree: React.FC<FolderTreeProps> = ({
  folders,
  selectedPath,
  onSelect,
  showCounts = true,
}) => {
  const tree = useMemo(() => makeTree(folders), [folders]);
  const [expanded, setExpanded] = useState<Set<string>>(new Set());

  const toggle = (path: string) => {
    setExpanded((current) => {
      const next = new Set(current);
      if (next.has(path)) next.delete(path);
      else next.add(path);
      return next;
    });
  };

  const renderNode = (node: FolderNode, depth: number): React.ReactNode => {
    const hasChildren = node.children.length > 0;
    const isExpanded = expanded.has(node.path);

    return (
      <React.Fragment key={node.path}>
        <div className={`folder-tree-row ${selectedPath === node.path ? "active" : ""}`} style={{ paddingLeft: 7 + depth * 14 }}>
          {hasChildren ? (
            <button
              type="button"
              className="folder-tree-toggle"
              aria-label={`${isExpanded ? "Collapse" : "Expand"} ${node.name}`}
              aria-expanded={isExpanded}
              onClick={() => toggle(node.path)}
            >
              {isExpanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            </button>
          ) : <span className="folder-tree-spacer" />}
          <button type="button" className="folder-tree-button" onClick={() => onSelect(node.path)}>
            <Folder size={13} />
            <span>{node.name}</span>
            {showCounts && typeof node.count === "number" && <small>{node.count}</small>}
          </button>
        </div>
        {hasChildren && isExpanded && node.children.map((child) => renderNode(child, depth + 1))}
      </React.Fragment>
    );
  };

  return <div className="folder-tree">{tree.map((node) => renderNode(node, 0))}</div>;
};
