import cv2
import json
from pathlib import Path
from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parent
CONFIG_FILE = PROJECT / "config.json"

VIDEO_PATH = Path.home() / "Downloads" / "bus_input.mp4"

MODEL_NAME = "yolo26n.pt"
TRACKER = "bytetrack.yaml"

CONFIDENCE = 0.25
INITIAL_PASSENGERS = 0
MAX_MISSED_FRAMES = 15

# Position of the tracking point within the person's box
TRACKING_POINT = 0.75
INSIDE_RATIO = 0.40
OUTSIDE_RATIO = 0.60

print("Starting Trotro Passenger Counter...", flush=True)

entries = 0
exits = 0

last_side = {}
passed_doorway = set()
last_seen = {}

frame_number = 0


def check_crossing(track_id, zone):

    if zone == "doorway":

        if track_id in last_side:
            passed_doorway.add(track_id)

        return None

    previous_side = last_side.get(track_id)

    crossed = track_id in passed_doorway

    last_side[track_id] = zone

    passed_doorway.discard(track_id)

    if (
        crossed
        and previous_side == "outside"
        and zone == "inside"
    ):
        return "IN"

    if (
        crossed
        and previous_side == "inside"
        and zone == "outside"
    ):
        return "OUT"

    return None

def reset_counter():

    global entries, exits, frame_number

    entries = 0
    exits = 0
    frame_number = 0

    last_side.clear()
    passed_doorway.clear()
    last_seen.clear()


#ROI
def select_doorway(frame):

    while True:

        print("Draw the doorway rectangle.")
        print("Press ENTER to confirm.")

        roi = cv2.selectROI(
            "Select Doorway",
            frame,
            showCrosshair=True,
            fromCenter=False
        )

        cv2.destroyWindow("Select Doorway")

        x, y, width, height = roi

        if width == 0 or height == 0:
            return None

        if width < 30 or height < 30:
            print("Rectangle is too small. Try again.")
            continue

        config = {
            "version": 2,
            "left": int(x),
            "right": int(x + width),
            "top": int(y),
            "bottom": int(y + height),
            "frame_width": frame.shape[1],
            "frame_height": frame.shape[0],
            "source": str(VIDEO_PATH)
        }

        return config




def save_config(config):

    temporary_file = CONFIG_FILE.with_suffix(".json.tmp")

    try:

        with open(temporary_file, "w", encoding="utf-8") as file:
            json.dump(config, file, indent=4)

        temporary_file.replace(CONFIG_FILE)

        print("Calibration saved successfully.")

    except OSError as error:

        print("Could not save calibration:", error)



def load_config(frame):

    if not CONFIG_FILE.exists():
        return None

    try:

        with open(CONFIG_FILE, "r", encoding="utf-8") as file:
            config = json.load(file)

        if not isinstance(config, dict):
            return None

        if config.get("version") != 2:
            return None

        if config.get("source") != str(VIDEO_PATH):
            return None

        if config.get("frame_width") != frame.shape[1]:
            return None

        if config.get("frame_height") != frame.shape[0]:
            return None

        left = config["left"]
        right = config["right"]
        top = config["top"]
        bottom = config["bottom"]

        if not all(
            type(value) is int
            for value in (left, right, top, bottom)
        ):
            return None

        if not (0 <= left < right <= frame.shape[1]):
            return None

        if not (0 <= top < bottom <= frame.shape[0]):
            return None

        if right - left < 30 or bottom - top < 30:
            return None

        print("Previous calibration loaded.")

        return config

    except (OSError, ValueError, KeyError):

        return None


def calculate_lines(config):

    doorway_width = config["right"] - config["left"]

    inside_line = (
        config["left"] + int(doorway_width * INSIDE_RATIO)
    )

    outside_line = (
        config["left"] + int(doorway_width * OUTSIDE_RATIO)
    )

    return inside_line, outside_line


def draw_guides(image, config, inside_line, outside_line):

    left = config["left"]
    right = config["right"] - 1

    top = config["top"]
    bottom = config["bottom"] - 1

    # White ROI rectangle
    cv2.rectangle(
        image,
        (left, top),
        (right, bottom),
        (255, 255, 255),
        1
    )

    # Yellow outside line
    cv2.line(
        image,
        (outside_line, top),
        (outside_line, bottom),
        (0, 255, 255),
        2
    )

    # Cyan inside line
    cv2.line(
        image,
        (inside_line, top),
        (inside_line, bottom),
        (255, 255, 0),
        2
    )




def draw_dashboard(image, entries, exits):

    occupancy = INITIAL_PASSENGERS + entries - exits

    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(
        image,
        f"IN: {entries}",
        (10, 23),
        font,
        0.55,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        image,
        f"OUT: {exits}",
        (90, 23),
        font,
        0.55,
        (0, 0, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        image,
        f"INSIDE: {occupancy}",
        (185, 23),
        font,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


print("Opening video...", flush=True)

video = cv2.VideoCapture(str(VIDEO_PATH))

if not video.isOpened():

    raise SystemExit(
        f"Could not open video: {VIDEO_PATH}"
    )

success, first_frame = video.read()

if not success:

    video.release()

    raise SystemExit("Could not read the first frame.")

print("Video opened successfully.")

print("Video dimensions:", first_frame.shape)



config = load_config(first_frame)

if config is None:

    config = select_doorway(first_frame)

    if config is None:

        video.release()

        raise SystemExit("Doorway selection cancelled.")

    save_config(config)


inside_line_x, outside_line_x = calculate_lines(config)

print("Inside line:", inside_line_x)
print("Outside line:", outside_line_x)

video.set(cv2.CAP_PROP_POS_FRAMES, 0)


print("Loading YOLO model...", flush=True)

model = YOLO(MODEL_NAME)

print("Model loaded successfully.")
print("Passenger counting started.")

print("Q - Quit")
print("C - Recalibrate")
print("R - Restart")
print("SPACE - Pause or resume")


try:

    while True:

        success, frame = video.read()

        # Automatically replay the video

        if not success:

            print("Video completed.")
            print("Total entries:", entries)
            print("Total exits:", exits)

            video.set(cv2.CAP_PROP_POS_FRAMES, 0)

            success, frame = video.read()



        for track_id, seen in list(last_seen.items()):

            if frame_number - seen > MAX_MISSED_FRAMES + 1:

                last_side.pop(track_id, None)

                passed_doorway.discard(track_id)

                

        results = model.track(
            frame,
            persist=True,
            tracker=TRACKER,
            classes=[0],
            conf=CONFIDENCE,
            verbose=False
        )

        result = next(iter(results))

        # Draw our own smaller bounding boxes
        image = frame.copy()

        boxes = result.boxes


        if boxes is not None and boxes.id is not None:

            track_ids = [
                int(value)
                for value in boxes.id.tolist()
            ]

            coordinates = boxes.xyxy.tolist()

            for track_id, bounds in zip(
                track_ids,
                coordinates
            ):

                left, top, right, bottom = bounds

                last_seen[track_id] = frame_number


            

                person_height = bottom - top

                x = int((left + right) / 2)

                y = int(
                    top + person_height * TRACKING_POINT
                )


                

                in_doorway_region = (
                    config["left"] <= x < config["right"]
                    and config["top"] <= y < config["bottom"]
                )


                # Ignore passengers outside ROI

                if not in_doorway_region:

                    last_side.pop(track_id, None)

                    passed_doorway.discard(track_id)

                    continue


                cv2.rectangle(
                    image,
                    (int(left), int(top)),
                    (int(right), int(bottom)),
                    (255, 120, 0),
                    2
                )

                cv2.putText(
                    image,
                    f"ID: {track_id}",
                    (int(left), max(20, int(top) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 120, 0),
                    2,
                    cv2.LINE_AA
                )


                

                cv2.circle(
                    image,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

                if x >= outside_line_x:

                    zone = "outside"

                elif x <= inside_line_x:

                    zone = "inside"

                else:

                    zone = "doorway"


                # Display current zone

                cv2.putText(
                    image,
                    zone,
                    (max(0, x - 25), max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA
                )

                event = check_crossing(track_id, zone)

                if event == "IN":

                    entries += 1

                    print(
                        f"Frame {frame_number} | "
                        f"ID {track_id} ENTERED | "
                        f"Total IN: {entries}"
                    )

                elif event == "OUT":

                    exits += 1

                    print(
                        f"Frame {frame_number} | "
                        f"ID {track_id} EXITED | "
                        f"Total OUT: {exits}"
                    )


        draw_guides(
            image,
            config,
            inside_line_x,
            outside_line_x
        )


        draw_dashboard(
            image,
            entries,
            exits
        )


        cv2.imshow(
            "Trotro Passenger Counter",
            image
        )

        key = cv2.waitKey(30) & 0xFF

        if key == 32:

            print("Video paused.")

            while True:

                key = cv2.waitKey(100) & 0xFF

                if key in (
                    32,
                    27,
                    ord("q"),
                    ord("Q"),
                    ord("r"),
                    ord("R"),
                    ord("c"),
                    ord("C")
                ):
                    break

        if key in (ord("q"), ord("Q"), 27):

            break



        if key in (ord("c"), ord("C")):

            new_config = select_doorway(frame)

            if new_config is not None:

                config = new_config

                save_config(config)

                inside_line_x, outside_line_x = (
                    calculate_lines(config)
                )

                reset_counter()

                video.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    0
                )

                model = YOLO(MODEL_NAME)

                print("Recalibration completed.")


  

        if key in (ord("r"), ord("R")):

            reset_counter()

            video.set(
                cv2.CAP_PROP_POS_FRAMES,
                0
            )

            model = YOLO(MODEL_NAME)

            print("Video restarted.")



finally:

    video.release()

    cv2.destroyAllWindows()

    print("Passenger counter closed.")