// Why the question cannot be sent, while it is too long.
export const LengthNotice = ({ text }: { text: null | string }) =>
  text === null ? null : (
    <p
      className="px-4 py-1 text-xs text-destructive"
      role="alert"
    >
      {text}
    </p>
  );
