pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import App

// The place of a summary being written: animated placeholder bars with a
// shimmer sweep. What the app does meanwhile is said above them.
ColumnLayout {
    id: skel
    spacing: 12

    Repeater {
        model: 5
        delegate: Rectangle {
            id: bar
            required property int index
            Layout.fillWidth: true
            Layout.rightMargin: [0, 60, 20, 120, 40][bar.index]
            Layout.preferredHeight: 14
            radius: 3
            color: Theme.block
            clip: true
            Rectangle {
                height: parent.height
                width: parent.width * 0.4
                gradient: Gradient {
                    orientation: Gradient.Horizontal
                    GradientStop {
                        position: 0.0
                        color: "transparent"
                    }
                    GradientStop {
                        position: 0.5
                        color: Theme.line2
                    }
                    GradientStop {
                        position: 1.0
                        color: "transparent"
                    }
                }
                NumberAnimation on x {
                    running: skel.visible
                    loops: Animation.Infinite
                    from: -bar.width * 0.4
                    to: bar.width
                    duration: 1250
                }
            }
        }
    }
}
