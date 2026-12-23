import QtQuick
import App

// A click target that is also a keyboard control: Tab reaches it, Space or
// Enter activates it, a screen reader announces it by `name`, and a ring shows
// while it has focus. Handle `activated`, not `clicked`, so every way in runs
// the same action. A MouseArea's `enabled` only stops the mouse, so the
// keyboard and screen-reader paths check it too.
MouseArea {
    id: area
    // What a screen reader announces for this control.
    required property string name
    // Whether the target is drawn filled with the accent, for its focus ring.
    property bool onAccent: false
    signal activated

    function activate(): void {
        if (area.enabled)
            area.activated();
    }

    // A key held down has done its work already, perhaps on the control before this one.
    function press(event: KeyEvent): void {
        if (!event.isAutoRepeat)
            area.activate();
    }

    cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
    activeFocusOnTab: area.enabled
    onClicked: area.activated()
    Keys.onSpacePressed: event => area.press(event)
    Keys.onReturnPressed: event => area.press(event)
    Keys.onEnterPressed: event => area.press(event)
    Accessible.role: Accessible.Button
    Accessible.name: area.name
    Accessible.focusable: area.enabled
    Accessible.onPressAction: area.activate()

    FocusRing {
        visible: area.activeFocus
        onAccent: area.onAccent
    }
}
