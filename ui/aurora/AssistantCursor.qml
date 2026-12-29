// Qt adaptation of the Freefall cursor orb and ripple (tonyd2wild, MIT).
import QtQuick

Item {
    id: cursor
    property bool landed: false
    property bool reducedMotion: false
    Accessible.ignored: true
    onLandedChanged: {
        if (landed && !reducedMotion) pulse.restart()
        else { pulse.stop(); ripple.opacity = 0 }
    }
    onReducedMotionChanged: {
        if (reducedMotion) { pulse.stop(); ripple.opacity = 0 }
    }
    Rectangle {
        id: ripple
        anchors.centerIn: parent
        width: 34; height: width; radius: width/2
        border.width: 2; border.color: "#2699FF"; color: "transparent"; opacity: 0
        ParallelAnimation {
            id: pulse
            NumberAnimation { target: ripple; property: "scale"; from: .87; to: 2.55; duration: 520; easing.type: Easing.OutCubic }
            NumberAnimation { target: ripple; property: "opacity"; from: .92; to: 0; duration: 520 }
        }
    }
    Item {
        width: 50; height: width; anchors.centerIn: parent
        scale: cursor.landed && !cursor.reducedMotion ? .79 : 1
        Behavior on scale { enabled: !cursor.reducedMotion; NumberAnimation { duration: 160; easing.type: Easing.OutCubic } }

        // Contrast rings stay legible on a dark player as well as a white canvas.
        Repeater {
            model: 5
            Rectangle {
                required property int index
                anchors.centerIn: parent; width: 34 + 5 * index; height: width; radius: width/2
                color: "transparent"; border.width: 5
                border.color: "#3989FF"; opacity: .15 - index * .026
            }
        }
        Rectangle {
            anchors.centerIn: parent; width: 35; height: width; radius: width/2
            border.color: "#B2133880"; border.width: 1; color: "#21B6ECFF"
        }
        Rectangle {
            anchors.centerIn: parent; width: 33; height: width; radius: width/2
            border.color: "#FEFFFFFF"; border.width: 2; color: "transparent"
        }
        Rectangle {
            anchors.centerIn: parent; width: 29; height: width; radius: width/2
            border.color: cursor.landed ? "#1F63DE" : "#376BFF"; border.width: 3; color: "transparent"
        }
        Item {
            anchors.fill: parent
            RotationAnimation on rotation {
                running: cursor.visible && !cursor.landed && !cursor.reducedMotion
                from: 0; to: 360; duration: 980; loops: Animation.Infinite
            }
            Rectangle {
                x: 21; y: 4; width: 8; height: width; radius: width/2
                color: "#04BBEE"; border.color: "white"; border.width: 1
            }
            Rectangle {
                x: 22; y: 38; width: 6; height: width; radius: width/2
                color: "#7954ED"; border.color: "white"; border.width: 1
            }
        }
        Rectangle {
            anchors.centerIn: parent; width: 5; height: width; radius: width/2
            border.color: "#FFFFFF"; border.width: 1; color: "#1640A8"
        }
    }
}
