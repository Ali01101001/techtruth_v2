"""
Web-enhanced component lookup.
Falls back to online search when local DB doesn't have the component.
Caches results to avoid repeated requests.
"""
import re
import json
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, field

# Try to import web tools — if unavailable, degrade gracefully
try:
    from kimi_tools import SearchWeb, FetchURL
    HAS_WEB = True
except Exception:
    HAS_WEB = False


@dataclass
class ComponentInfo:
    name: str
    category: str  # gpu, cpu, ssd, psu, etc.
    msrp_usd: Optional[int] = None
    specs: Dict[str, Any] = field(default_factory=dict)
    source: str = "local"  # local | web


class WebEnhancedLookup:
    """
    Hybrid lookup: local JSON first, then web search.
    No hardcoded lists — everything is discovered dynamically.
    """

    def __init__(self, db_path: str = "data/specs_db.json", cache_path: str = "data/web_cache.json"):
        self.db_path = Path(db_path)
        self.cache_path = Path(cache_path)
        self._local: Dict[str, Any] = {}
        self._cache: Dict[str, Dict] = {}
        self._load_local()
        self._load_cache()

    # ───────────────────────── local JSON ─────────────────────────
    def _load_local(self):
        if self.db_path.exists():
            try:
                with open(self.db_path, "r", encoding="utf-8") as f:
                    self._local = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._local = {}

    def _load_cache(self):
        if self.cache_path.exists():
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    self._cache = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._cache = {}

    def _save_cache(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self._cache, f, indent=2, ensure_ascii=False)

    # ───────────────────────── public API ─────────────────────────
    def find(self, name: str, category: str = "gpu") -> Optional[ComponentInfo]:
        """Find component info. Local first, then web, then cache."""
        key = f"{category}:{name.lower().replace(' ', '')}"

        # 1. Cache
        if key in self._cache:
            data = self._cache[key]
            return ComponentInfo(
                name=data.get("name", name),
                category=category,
                msrp_usd=data.get("msrp_usd"),
                specs=data.get("specs", {}),
                source="cache",
            )

        # 2. Local DB
        local = self._find_local(name, category)
        if local:
            return local

        # 3. Web (only if tools available)
        if HAS_WEB:
            web = self._search_web(name, category)
            if web:
                self._cache[key] = {
                    "name": web.name,
                    "msrp_usd": web.msrp_usd,
                    "specs": web.specs,
                }
                self._save_cache()
                return web

        return None

    # ───────────────────────── local helpers ─────────────────────────
    def _find_local(self, name: str, category: str) -> Optional[ComponentInfo]:
        mapping = {
            "gpu": "gpus",
            "cpu": "cpus",
            "ssd": "ssds",
            "psu": "psus",
            "monitor": "monitors",
            "motherboard": "motherboards",
            "cooler": "coolers",
            "case": "cases",
        }
        section = mapping.get(category, category + "s")
        items = self._local.get(section, [])

        norm = name.lower().replace(" ", "").replace("-", "")
        best = None
        best_score = 0
        for item in items:
            db_name = item.get("name", "").lower().replace(" ", "").replace("-", "")
            if norm == db_name:
                return ComponentInfo(
                    name=item.get("name", name),
                    category=category,
                    msrp_usd=item.get("price_usd"),
                    specs=item,
                    source="local",
                )
            # partial match
            if norm in db_name or db_name in norm:
                score = len(db_name) / max(len(norm), 1)
                if score > best_score:
                    best_score = score
                    best = item
        if best and best_score > 0.5:
            return ComponentInfo(
                name=best.get("name", name),
                category=category,
                msrp_usd=best.get("price_usd"),
                specs=best,
                source="local",
            )
        return None

    # ───────────────────────── web helpers ─────────────────────────
    def _search_web(self, name: str, category: str) -> Optional[ComponentInfo]:
        """Lightweight web search for MSRP + key specs."""
        if category == "gpu":
            return self._search_gpu_web(name)
        if category == "cpu":
            return self._search_cpu_web(name)
        # fallback — just price search
        return self._search_generic_price(name, category)

    def _search_gpu_web(self, name: str) -> Optional[ComponentInfo]:
        query = f"{name} MSRP price USD specs memory bus"
        try:
            results = SearchWeb(query=query, limit=3, include_content=True)
        except Exception:
            return None

        msrp = None
        vram = None
        bus = None
        for r in results:
            content = r.get("content", "")
            # Extract MSRP patterns: $399, $499, MSRP $399
            price_matches = re.findall(r"MSRP[\s:]*\$?(\d{3,4})", content, re.IGNORECASE)
            if not price_matches:
                price_matches = re.findall(r"\$(\d{3,4})\s*USD", content, re.IGNORECASE)
            if price_matches:
                msrp = int(price_matches[0])
            # Extract VRAM
            vram_matches = re.findall(r"(\d{1,2})GB\s*(?:GDDR[567X]|HBM)", content, re.IGNORECASE)
            if vram_matches:
                vram = int(vram_matches[0])
            # Extract bus width
            bus_matches = re.findall(r"(\d{3})[-\s]?bit", content, re.IGNORECASE)
            if bus_matches:
                bus = int(bus_matches[0])

        if msrp or vram:
            return ComponentInfo(
                name=name,
                category="gpu",
                msrp_usd=msrp,
                specs={"vram_gb": vram, "bus_width": bus},
                source="web",
            )
        return None

    def _search_cpu_web(self, name: str) -> Optional[ComponentInfo]:
        query = f"{name} MSRP price USD specs cores TDP"
        try:
            results = SearchWeb(query=query, limit=3, include_content=True)
        except Exception:
            return None

        msrp = None
        cores = None
        tdp = None
        for r in results:
            content = r.get("content", "")
            price_matches = re.findall(r"MSRP[\s:]*\$?(\d{3,4})", content, re.IGNORECASE)
            if not price_matches:
                price_matches = re.findall(r"\$(\d{3,4})\s*USD", content, re.IGNORECASE)
            if price_matches:
                msrp = int(price_matches[0])
            core_matches = re.findall(r"(\d+)\s*cores?", content, re.IGNORECASE)
            if core_matches:
                cores = int(core_matches[0])
            tdp_matches = re.findall(r"(\d{2,3})W", content)
            if tdp_matches:
                tdp = int(tdp_matches[0])

        if msrp or cores:
            return ComponentInfo(
                name=name,
                category="cpu",
                msrp_usd=msrp,
                specs={"cores": cores, "tdp_watts": tdp},
                source="web",
            )
        return None

    def _search_generic_price(self, name: str, category: str) -> Optional[ComponentInfo]:
        query = f"{name} price USD MSRP"
        try:
            results = SearchWeb(query=query, limit=2, include_content=True)
        except Exception:
            return None
        for r in results:
            content = r.get("content", "")
            price_matches = re.findall(r"\$(\d{2,4})", content)
            if price_matches:
                return ComponentInfo(
                    name=name,
                    category=category,
                    msrp_usd=int(price_matches[0]),
                    specs={},
                    source="web",
                )
        return None
