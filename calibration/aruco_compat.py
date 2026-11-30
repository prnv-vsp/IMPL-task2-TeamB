"""ArUco detection on both OpenCV APIs: >= 4.7 (cv2.aruco.ArucoDetector) and older (cv2.aruco.detectMarkers,
e.g. the lab PC's ROS / system OpenCV 4.5)."""
import cv2


def detect(gray, dictionary=cv2.aruco.DICT_4X4_50, subpix=False):
    """-> (corners, ids, rejected) as detectMarkers returns them."""
    aruco = cv2.aruco
    d = aruco.getPredefinedDictionary(dictionary)
    if hasattr(aruco, 'ArucoDetector'):
        p = aruco.DetectorParameters()
        if subpix:
            p.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        return aruco.ArucoDetector(d, p).detectMarkers(gray)
    p = aruco.DetectorParameters_create()
    if subpix:
        p.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    return aruco.detectMarkers(gray, d, parameters=p)
