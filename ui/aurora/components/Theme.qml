pragma Singleton
import QtQuick
QtObject {
    property bool reducedMotion: false
    readonly property color background: "#EDF0FC"
    readonly property color surface: "#F0F3FF"
    readonly property color card: "#F8FAFF"
    readonly property color cardAlt: "#E9EFFF"
    readonly property color outline: "#CDD7F1"
    readonly property color text: "#101B48"
    readonly property color muted: "#53628A"
    readonly property color accent: "#1755EB"
    readonly property color warning: "#966014"
    readonly property color error: "#B33C58"
    readonly property color success: "#16715F"
    readonly property string fontFamily: Qt.platform.os === "windows" ? "Segoe UI" : "DejaVu Sans"
}
