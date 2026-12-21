// Qt adaptation of the Freefall cursor orb and ripple (tonyd2wild, MIT).
import QtQuick
Item {
    id: cursor
    property bool landed: false
    onLandedChanged: if (landed) pulse.restart()
    Rectangle {
        id: ripple; anchors.centerIn: parent; width: 20; height: width; radius: 10
        border.width: 2; border.color: "#38BDF8"; color: "transparent"; opacity: 0
        ParallelAnimation {
            id: pulse
            NumberAnimation { target: ripple; property: "scale"; from: .7; to: 4.2; duration: 700; easing.type: Easing.OutCubic }
            NumberAnimation { target: ripple; property: "opacity"; from: .95; to: 0; duration: 700 }
        }
    }
    Repeater {
        model: 6
        Rectangle {
            required property int index
            anchors.centerIn: parent; width: 27 + 6 * index; height: width; radius: width/2
            color: "#38BDF8"; opacity: .092 - index*.011
        }
    }
    Rectangle {
        anchors.centerIn: parent; width: 24; height: width; radius: 12
        border.color: "#E0F2FE"; border.width: 2
        gradient: Gradient {
            GradientStop { position: 0; color: "#F238BDF8" }
            GradientStop { position: 1; color: "#BE6366F1" }
        }
        scale: cursor.landed ? .66 : 1.0
        Behavior on scale { NumberAnimation { duration: 180; easing.type: Easing.OutBack } }
    }
    Rectangle { anchors.centerIn: parent; width: 5; height: 5; radius: 3; color: "white" }
}
