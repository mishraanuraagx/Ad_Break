from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector

def detect_scenes(video_path, threshold=30.0):
    # Video manager handles video loading, decoding frames and managing playback.
    video_manager = VideoManager([video_path])
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    video_manager.start() # video manager setup and start is required prior to running scene detect
    scene_manager.detect_scenes(frame_source=video_manager)
    return scene_manager.get_scene_list()
