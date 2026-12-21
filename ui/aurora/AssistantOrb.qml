import QtQuick

Item {
    id: orb
    property bool pulsing: false
    property bool listening: false
    property real level: 0
    implicitHeight: 44; implicitWidth: 44
    Rectangle {
        width: parent.width; height: width; radius: width/2
        anchors.centerIn: parent; color: orb.listening ? "#31DFC4" : "#7383FF"
        opacity: .22; scale: orb.listening ? 1 + orb.level * .25 : 1
        Behavior on scale { NumberAnimation { duration: 75 } }
    }
    Rectangle {
        anchors.centerIn: parent; width: parent.width*.83; height: width; radius: width/2
        border.width: 1.4; border.color: "#FFFFFF"
        gradient: Gradient {
            GradientStop { position: 0; color: "#57EDE3" }
            GradientStop { position: 0.48; color: "#337BFD" }
            GradientStop { position: 1; color: "#874EE7" }
        }
        RotationAnimation on rotation {
            running: orb.pulsing && orb.visible; from: 0; to: 360; duration: orb.listening ? 1400 : 3400
            loops: Animation.Infinite
        }
    }
    Row {
        anchors.centerIn: parent; spacing: 2
        Repeater {
            model: 5
            Rectangle {
                required property int index
                anchors.verticalCenter: parent.verticalCenter
                color: "white"; width: 2.4; radius: 1.2
                height: 16 - Math.abs(index-2)*5
                SequentialAnimation on scale {
                    running: orb.pulsing && orb.visible
                    loops: Animation.Infinite
                    NumberAnimation { from: 0.65; to: 1.22; easing.type: Easing.InOutSine; duration: 200+index*67 }
                    NumberAnimation { to: 0.65; easing.type: Easing.InOutSine; duration: 250+index*48 }
                }
            }
        }
    }
}
