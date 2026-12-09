class BaseSceneIndex:
    """Unified interface for querying scene/frame info without touching the filesystem at sample time.

    Each concrete subclass knows its dataset's directory layout and naming
    convention.  After :meth:`build` (expensive NFS scan, done once) or
    :meth:`load_cache` (cheap JSON read), every query is a pure in-memory
    computation -- no ``listdir`` / ``scandir`` calls.

    Soft ABC: methods return default values (no ``@abstractmethod``).
    """

    @property
    def n_scenes(self) -> int:
        """Total number of usable scenes in the index."""
        return 0

    def n_frames(self, scene_idx: int) -> int:
        """Number of frames in scene *scene_idx*."""
        return 0

    def frame_path(self, scene_idx: int, frame_idx: int) -> str:
        """Absolute path to the *frame_idx*-th image of scene *scene_idx*.

        Computed from naming convention + cached metadata.  **No filesystem call.**
        """
        return ""

    def scene_name(self, scene_idx: int) -> str:
        """Human-readable identifier for the scene (e.g., directory name)."""
        return ""

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def build(self, source_dir: str, **kwargs) -> None:
        """Scan the filesystem once to populate the index.  Expensive (NFS walk)."""
        pass

    def save_cache(self, cache_path: str) -> None:
        """Serialize the index to disk."""
        pass

    def load_cache(self, cache_path: str) -> bool:
        """Try to load a previously saved index.  Returns ``True`` on hit."""
        return False

    def filter_by_min_frames(self, min_frames: int) -> None:
        """Drop scenes with fewer than *min_frames* frames (in-place)."""
        pass
